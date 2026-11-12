"""Is it a drone, will it fly, what breaks first? Each check says why and how to fix it.

Levels: ``fail`` (it will not fly, or something burns / resets), ``warn`` (it flies, but
expect trouble), ``ok``, ``info``. Messages are in English and Russian.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from drone_sim.build import parts
from drone_sim.build.analysis import FlightResult, Spreads
from drone_sim.build.assemble import GPIO_V, Assembly, mosfet_on_resistance
from drone_sim.calc import Performance
from drone_sim.config import DroneConfig, G
from drone_sim.fc.mixer import UncontrollableLayoutError, check_allocation
from drone_sim.physics.airframe import Airframe
from drone_sim.physics.battery import EMPTY_V, Battery
from drone_sim.physics.propulsion import RotorModel

LEVELS = ("fail", "warn", "info", "ok")

# Where "short bursts only" becomes "it breaks" [E]: a motor's rating is already a 60 s
# burst figure (A2212/13T: 13 A for 60 s), so 25 % over it heats ~1.6x faster still; a
# LiPo at 1.5x what it really gives sags past its limits and puffs.
MOTOR_OVERLOAD = 1.25
BATTERY_OVERLOAD = 1.5
DRIVER_OVERLOAD = 1.25
DRIVER_MARGIN = 0.85  # full-throttle current above this share of the rating: no margin
# Full throttle that burns something in under BURN_FAIL_S is a punch-out away from a
# crash; under BURN_WARN_S it is a long climb away.
BURN_FAIL_S = 30.0
BURN_WARN_S = 120.0
# Per-cell voltage under load below which a cell ages fast if held there.
SAG_DEEP_V = {"lipo": 3.0, "liion": 2.8}


@dataclass(frozen=True)
class Check:
    level: str
    topic: str
    en: str
    ru: str
    fix_en: str = ""
    fix_ru: str = ""

    def text(self, lang: str) -> tuple[str, str]:
        return (self.ru, self.fix_ru) if lang == "ru" else (self.en, self.fix_en)


def _c(level, topic, en, ru, fix_en="", fix_ru=""):
    return Check(level, topic, en, ru, fix_en, fix_ru)


def _structure(asm: Assembly, cfg: DroneConfig) -> list[Check]:
    out = []
    af = Airframe.from_config(cfg)
    rot = RotorModel.from_config(cfg)
    try:
        check_allocation(af.allocation_matrix(rot.torque_to_thrust))
        out.append(
            _c(
                "ok",
                "layout",
                f"{af.motor_count} motors, all axes controllable",
                f"{af.motor_count} мотора(ов), управляются все оси",
            )
        )
    except UncontrollableLayoutError as exc:
        out.append(
            _c(
                "fail",
                "layout",
                str(exc),
                "раскладка моторов не управляема: например, все винты крутятся в одну "
                "сторону (нет рыскания), моторы на одной линии или центр масс вне моторов",
                "alternate CW / CCW props; put the motors around the centre of mass",
                "чередуйте винты CW / CCW, расставьте моторы вокруг центра масс",
            )
        )
    # Propellers hitting each other or the body.
    d = cfg.propeller.diameter
    xy = af.motor_xy
    gaps = [float(np.linalg.norm(a - b)) - d for a, b in itertools.combinations(xy, 2)]
    worst = min(gaps)
    if worst < 0.003:
        out.append(
            _c(
                "fail",
                "props",
                f"propellers overlap by {-worst * 1000:.0f} mm: they will hit each other",
                f"винты перекрываются на {-worst * 1000:.0f} мм: они ударятся друг о друга",
                "smaller props or a larger frame (motor spacing >= 1.45 x prop diameter "
                "for a quad-X)",
                "винты меньше или рама больше (для квадро-X расстояние между моторами по "
                "диагонали >= 1,45 диаметра винта)",
            )
        )
    elif worst < 0.1 * d:
        out.append(
            _c(
                "warn",
                "props",
                f"only {worst * 1000:.0f} mm between prop tips",
                f"между концами винтов всего {worst * 1000:.0f} мм",
                "frames flex: keep >= 10 % of the diameter",
                "рама гнётся: оставьте >= 10 % диаметра",
            )
        )
    hx, hy, _ = af.body_half
    reach = min(float(np.hypot(*p)) for p in xy) - d / 2
    if reach < 0.8 * min(hx, hy):
        out.append(
            _c(
                "warn",
                "props",
                "prop discs reach over the central body",
                "диски винтов заходят на центральную часть (плата, батарея)",
                "wires and the battery strap will be cut: longer arms or smaller props",
                "провода и ремешок батареи попадут под винты: длиннее лучи или меньше винты",
            )
        )
    return out


def _driver(asm: Assembly, nominal: Performance) -> list[Check]:
    out = []
    drv, spec = asm.driver, asm.spec
    brushed = spec.motor.type == "brushed"
    if brushed and drv.kind == "esc":
        return [
            _c(
                "fail",
                "driver",
                "a brushless ESC cannot drive a brushed (coreless) motor",
                "бесколлекторный ESC не может крутить коллекторный мотор",
                "use logic-level MOSFETs (AO3400 class) or a DRV8833-class bridge",
                "нужны логические MOSFET (класс AO3400) или мост класса DRV8833",
            )
        ]
    if not brushed and drv.kind != "esc":
        return [
            _c(
                "fail",
                "driver",
                "a brushless motor needs an ESC (3-phase), not a MOSFET / bridge",
                "бесколлекторному мотору нужен ESC (3 фазы), а не MOSFET или H-мост",
                "one ESC per motor, rated above the motor's max current",
                "по ESC на мотор, с током выше максимального тока мотора",
            )
        ]
    i_hover = nominal.hover_current_a / asm.n_motors
    i_max = nominal.max_motor_current_a
    if drv.kind == "mosfet":
        vth = drv.gate_threshold_max_v
        r = mosfet_on_resistance(drv)
        if vth is None:
            out.append(
                _c(
                    "warn",
                    "driver",
                    "MOSFET gate threshold unknown",
                    "порог открытия MOSFET (Vgs(th)) не указан",
                    "use a logic-level part: Vgs(th) max <= 1.5 V, Rds(on) given at 2.5 V",
                    "берите логический: Vgs(th) max <= 1,5 В и Rds(on) указан при 2,5 В",
                )
            )
        elif vth >= 2.5:
            out.append(
                _c(
                    "fail",
                    "driver",
                    f"MOSFET is not logic-level (Vgs(th) up to {vth:g} V): a {GPIO_V} V ESP32 "
                    f"pin barely opens it (~{r:.1f} ohm instead of milliohms)",
                    f"MOSFET не логический (Vgs(th) до {vth:g} В): вывод ESP32 {GPIO_V} В его "
                    f"почти не открывает (~{r:.1f} Ом вместо миллиом), моторы еле крутятся",
                    "logic-level MOSFET: Vgs(th) max <= 1.5 V (AO3400, SI2302 class)",
                    "логический MOSFET: Vgs(th) max <= 1,5 В (класс AO3400, SI2302)",
                )
            )
        elif vth > 1.6:
            out.append(
                _c(
                    "warn",
                    "driver",
                    f"MOSFET threshold up to {vth:g} V: only partly open at {GPIO_V} V "
                    f"(~{(r or 0) * 1000:.0f} mOhm)",
                    f"порог MOSFET до {vth:g} В: при {GPIO_V} В открыт не полностью "
                    f"(~{(r or 0) * 1000:.0f} мОм)",
                )
            )
        else:
            out.append(
                _c(
                    "ok",
                    "driver",
                    f"logic-level MOSFET, ~{(r or 0.05) * 1000:.0f} mOhm at 3.3 V",
                    f"логический MOSFET, ~{(r or 0.05) * 1000:.0f} мОм при 3,3 В",
                )
            )
        if drv.flyback_diode is False:
            out.append(
                _c(
                    "fail",
                    "driver",
                    "no flyback diode across the motors",
                    "нет обратного диода на моторах",
                    "a Schottky diode (SS14 / 1N5819) across each motor: the motor's "
                    "voltage spikes otherwise kill the MOSFET and reset the ESP32",
                    "диод Шоттки (SS14 / 1N5819) параллельно каждому мотору: иначе выбросы "
                    "напряжения убивают MOSFET и перезагружают ESP32",
                )
            )
        elif drv.flyback_diode is None:
            out.append(
                _c(
                    "warn",
                    "driver",
                    "flyback diodes not mentioned",
                    "про обратные диоды не сказано",
                    "add a Schottky diode (SS14 / 1N5819) across each motor",
                    "поставьте диод Шоттки (SS14 / 1N5819) параллельно каждому мотору",
                )
            )
    if drv.kind == "h_bridge":
        v_min = spec.battery.cells * 3.3
        if drv.min_supply_v is not None and drv.min_supply_v > v_min:
            out.append(
                _c(
                    "fail",
                    "driver",
                    f"the bridge needs >= {drv.min_supply_v:g} V, the pack sags to ~{v_min:.1f} V",
                    f"мосту нужно >= {drv.min_supply_v:g} В, а батарея проседает до ~{v_min:.1f} В",
                    "logic-level MOSFETs or a DRV8833-class bridge (from 2.7 V)",
                    "логические MOSFET или мост класса DRV8833 (от 2,7 В)",
                )
            )
        if drv.drop_v is not None and drv.drop_v > 0.15 * spec.battery.cells * 3.7:
            out.append(
                _c(
                    "fail",
                    "driver",
                    f"bipolar bridge loses ~{drv.drop_v:g} V: a big part of the battery voltage",
                    f"биполярный мост теряет ~{drv.drop_v:g} В — большую часть напряжения батареи",
                    "MOSFET switches (milliohms instead of volts)",
                    "MOSFET-ключи (миллиомы вместо вольт)",
                )
            )
    if drv.max_current_a is not None:
        peak = drv.peak_a or drv.max_current_a
        if i_hover > drv.max_current_a:
            out.append(
                _c(
                    "fail",
                    "driver",
                    f"hover needs {i_hover:.1f} A per motor, the driver is rated {drv.max_current_a:g} A",
                    f"висению нужно {i_hover:.1f} А на мотор, драйвер рассчитан на {drv.max_current_a:g} А",
                    "a driver rated for at least the full-throttle current",
                    "драйвер с током не меньше тока на полном газе",
                )
            )
        elif i_max > peak:
            out.append(
                _c(
                    "fail" if i_max > DRIVER_OVERLOAD * peak else "warn",
                    "driver",
                    f"full throttle {i_max:.1f} A per motor > driver {peak:g} A",
                    f"полный газ {i_max:.1f} А на мотор > {peak:g} А драйвера",
                    "limit throttle in the firmware or a stronger driver",
                    "ограничьте газ в прошивке или возьмите драйвер мощнее",
                )
            )
        elif i_max > DRIVER_MARGIN * drv.max_current_a:
            out.append(
                _c(
                    "warn",
                    "driver",
                    f"driver current at its limit ({i_max:.1f} A at full throttle, rated "
                    f"{drv.max_current_a:g} A): cheap drivers are rated optimistically",
                    f"ток драйвера на пределе ({i_max:.1f} А на полном газе при "
                    f"{drv.max_current_a:g} А): дешёвые драйверы размечены оптимистично",
                    f"a driver rated >= {i_max / DRIVER_MARGIN:.0f} A",
                    f"драйвер на >= {i_max / DRIVER_MARGIN:.0f} А",
                )
            )
        else:
            out.append(
                _c(
                    "ok",
                    "driver",
                    f"driver current OK ({i_max:.1f} A max vs {drv.max_current_a:g} A)",
                    f"ток драйвера в норме ({i_max:.1f} А макс. при {drv.max_current_a:g} А)",
                )
            )
    if drv.kind == "esc":
        cells = spec.battery.cells
        if drv.cells and not drv.cells[0] <= cells <= drv.cells[1]:
            out.append(
                _c(
                    "fail",
                    "driver",
                    f"ESC is for {drv.cells[0]}-{drv.cells[1]}S, battery is {cells}S",
                    f"ESC рассчитан на {drv.cells[0]}-{drv.cells[1]}S, а батарея {cells}S",
                    "an ESC rated for this cell count",
                    "ESC под это число банок",
                )
            )
        if drv.signal == "pwm50":
            out.append(
                _c(
                    "warn",
                    "driver",
                    "50 Hz servo signal: each command waits up to 20 ms",
                    "сигнал 50 Гц (как у сервы): каждая команда ждёт до 20 мс",
                    "drive the ESCs at 400 Hz PWM, OneShot or DShot from the ESP32",
                    "подавайте на ESC ШИМ 400 Гц, OneShot или DShot с ESP32",
                )
            )
        if asm.facts.get("esc_signal_assumed"):
            out.append(
                _c(
                    "info",
                    "driver",
                    "ESC signal not given: 400 Hz PWM assumed",
                    "сигнал ESC не указан: принят ШИМ 400 Гц",
                    "set driver.signal: pwm50 / pwm400 / oneshot / dshot (from the ESC listing)",
                    "укажите driver.signal: pwm50 / pwm400 / oneshot / dshot (из описания ESC)",
                )
            )
        if spec.controller.powered_from == "bec" and not drv.bec_v:
            out.append(
                _c(
                    "fail",
                    "power",
                    "controller powered from the ESC's BEC, but the ESC has none",
                    "контроллер питается от BEC регулятора, но у ESC нет BEC",
                    "a 5 V buck converter from the battery",
                    "понижающий DC-DC 5 В от батареи",
                )
            )
    return out


def _power(
    asm: Assembly, cfg: DroneConfig, nominal: Performance, ambient_c: float = 25.0
) -> list[Check]:
    out, f, c = [], asm.facts, asm.spec.controller
    if c.powered_from == "bec" and asm.driver.kind == "esc" and not asm.driver.bec_v:
        return []  # no BEC to power it: _driver fails that, nothing here holds
    reg = asm.regulator
    v_in, heat = f["regulator_in_v"], f["regulator_heat_w"]
    src_en = (
        "the ESC's BEC" if c.powered_from == "bec" else f"a full {asm.spec.battery.cells}S pack"
    )
    src_ru = (
        "BEC регулятора" if c.powered_from == "bec" else f"полной батареи {asm.spec.battery.cells}S"
    )
    if v_in > reg.max_in_v:
        out.append(
            _c(
                "fail",
                "power",
                f"{reg.label} takes at most {reg.max_in_v:g} V, but gets {v_in:.1f} V from {src_en}: "
                "it (and the board) will burn",
                f"{reg.label} выдерживает максимум {reg.max_in_v:g} В, а получает {v_in:.1f} В от "
                f"{src_ru}: сгорит вместе с платой",
                "power the board from a 5 V BEC / buck converter (to its 5V pin), or pick a "
                "regulator rated for the pack voltage",
                "питайте плату от BEC или понижающего DC-DC 5 В (на вывод 5V) или возьмите "
                "стабилизатор, рассчитанный на напряжение батареи",
            )
        )
    elif heat > parts.LINEAR_HEAT_WARN_W:
        level = "fail" if heat > parts.LINEAR_HEAT_FAIL_W else "warn"
        out.append(
            _c(
                level,
                "power",
                f"{reg.label} burns ~{heat:.1f} W dropping {v_in:.1f} V to 3.3 V: it overheats "
                "and shuts down" + (" in flight" if level == "fail" else " on a warm day"),
                f"{reg.label} греется на ~{heat:.1f} Вт, понижая {v_in:.1f} В до 3,3 В: "
                "перегреется и отключится" + (" в полёте" if level == "fail" else " в жару"),
                "a 5 V buck converter in front of it (or a BEC), so the linear regulator drops "
                "only ~1.7 V",
                "поставьте перед ним понижающий DC-DC на 5 В (или BEC), чтобы линейный "
                "стабилизатор гасил только ~1,7 В",
            )
        )
    if f["rail_a"] > reg.max_a:
        out.append(
            _c(
                "fail",
                "power",
                f"{reg.label} gives {reg.max_a:g} A, the ESP32 peaks at ~{f['rail_a']:.2f} A (Wi-Fi)",
                f"{reg.label} даёт {reg.max_a:g} А, а ESP32 в пике берёт ~{f['rail_a']:.2f} А (Wi-Fi)",
                "a regulator rated >= 0.5 A (ME6211, RT9080)",
                "стабилизатор на >= 0,5 А (ME6211, RT9080)",
            )
        )
    # Battery voltage under load at the end of a flight (20 % left) and on a full punch.
    hover = Battery(cfg.battery, soc=0.2, ambient_c=ambient_c)
    v_end = hover.open_circuit_voltage - nominal.hover_current_a * hover.r0 * 1.5
    fresh = Battery(cfg.battery, soc=1.0, ambient_c=ambient_c)
    v_punch = fresh.open_circuit_voltage - nominal.max_current_a * fresh.r0
    v_mid = Battery(cfg.battery, soc=0.6, ambient_c=ambient_c)
    v_hover = v_mid.open_circuit_voltage - nominal.hover_current_a * v_mid.r0 * 1.5
    bo = f["brownout_v"]
    where = "battery" if c.powered_from == "battery" else "ESC BEC"
    detail_en = (
        f"brownout at {bo:.2f} V battery ({reg.label} drops {f['regulator_dropout_v']:.2f} V"
        f"{', +0.15 V spikes without a capacitor' if f['supply_margin_v'] else ''})"
    )
    detail_ru = (
        f"сброс при {bo:.2f} В на батарее ({reg.label} теряет {f['regulator_dropout_v']:.2f} В"
        f"{', +0,15 В на выбросы без конденсатора' if f['supply_margin_v'] else ''})"
    )
    if bo > v_hover:
        out.append(
            _c(
                "fail",
                "power",
                f"the ESP32 resets in a plain hover: battery ~{v_hover:.2f} V under load, {detail_en}",
                f"ESP32 перезагрузится уже в висении: батарея ~{v_hover:.2f} В под нагрузкой, {detail_ru}",
                "a low-dropout regulator (ME6211 / RT9080) or a buck-boost, fed straight from "
                "the battery, plus 22-100 uF + 0.1 uF at the ESP32",
                "стабилизатор с малым падением (ME6211 / RT9080) или buck-boost прямо от "
                "батареи, плюс 22-100 мкФ и 0,1 мкФ у ESP32",
            )
        )
    elif bo > v_end or bo > v_punch:
        when_en = "on a full-throttle punch" if bo > v_punch else "near the end of the battery"
        when_ru = "при резком полном газе" if bo > v_punch else "к концу батареи"
        out.append(
            _c(
                "warn",
                "power",
                f"the ESP32 may reset {when_en}: {detail_en}",
                f"ESP32 может перезагрузиться {when_ru}: {detail_ru}",
                "low-dropout regulator + 22-100 uF capacitor at the ESP32",
                "стабилизатор с малым падением + конденсатор 22-100 мкФ у ESP32",
            )
        )
    else:
        out.append(
            _c(
                "ok",
                "power",
                f"controller supply holds ({where}; {detail_en})",
                f"питание контроллера держится ({'батарея' if where == 'battery' else 'BEC'}; {detail_ru})",
            )
        )
    if bo <= v_hover and f["out_of_spec_v"] > v_hover:
        out.append(
            _c(
                "warn",
                "power",
                "the 3.3 V rail runs below the ESP32's 3.0 V minimum in hover",
                "линия 3,3 В в висении ниже минимума ESP32 (3,0 В): возможны сбои Wi-Fi и флеша",
                "low-dropout regulator",
                "стабилизатор с малым падением",
            )
        )
    if c.capacitor_uf < 22:
        out.append(
            _c(
                "info",
                "power",
                "no bulk capacitor at the controller",
                "нет конденсатора по питанию контроллера",
                "22-100 uF + 0.1 uF right at the ESP32 3.3 V pin",
                "22-100 мкФ + 0,1 мкФ прямо у вывода 3,3 В ESP32",
            )
        )
    if asm.n_motors > asm.board.pwm_channels:
        out.append(
            _c(
                "fail",
                "controller",
                f"{asm.board.label} has {asm.board.pwm_channels} PWM channels, {asm.n_motors} motors",
                f"у {asm.board.label} {asm.board.pwm_channels} каналов ШИМ, а моторов {asm.n_motors}",
            )
        )
    return out


def _battery(asm: Assembly, nominal: Performance, spreads: Spreads) -> list[Check]:
    out, notes, b = [], asm.facts["battery_notes"], asm.spec.battery
    imax = asm.facts["battery_max_a"]
    if "fake_label" in notes:
        out.append(
            _c(
                "fail",
                "battery",
                f"{b.capacity_mah:g} mAh is impossible for an {b.cell_size} (max ~{parts.LIION_CELLS[b.cell_size]['max_mah']:.0f}): "
                "a fake label, such cells measure 240-1100 mAh and give ~2 A",
                f"{b.capacity_mah:g} мА·ч для {b.cell_size} невозможно (максимум ~{parts.LIION_CELLS[b.cell_size]['max_mah']:.0f}): надпись поддельная, "
                "такие элементы на деле 240-1100 мА·ч и дают ~2 А",
                "branded high-drain cells (Samsung 25R / Sony VTC6 / Molicel class)",
                "фирменные токоотдачные (Samsung 25R, Sony VTC6, Molicel)",
            )
        )
    if "no_c_rating" in notes:
        out.append(
            _c(
                "warn",
                "battery",
                "no C rating: a LiPo sold for gadgets gives ~1-2 C, not motor currents",
                "C-рейтинг не указан: LiPo для гаджетов отдаёт ~1-2C, а не ток моторов",
                "an RC LiPo with a C rating (20C+)",
                "аккумулятор для RC с C-рейтингом (20C и выше)",
            )
        )
    if "max_current_assumed" in notes:
        out.append(
            _c(
                "warn",
                "battery",
                "cell current rating unknown: ~2C assumed",
                "допустимый ток элементов неизвестен: принято ~2C",
                "give cell_max_current_a from the datasheet",
                "укажите cell_max_current_a из даташита",
            )
        )
    if nominal.thrust_to_weight < 1.0:
        # It cannot hover, so there is no hover current: judge the full-throttle attempt.
        if nominal.max_current_a > imax:
            out.append(
                _c(
                    "fail",
                    "battery",
                    f"trying to lift off it draws {nominal.max_current_a:.1f} A, the battery is "
                    f"good for ~{imax:.1f} A",
                    f"при попытке взлететь ток {nominal.max_current_a:.1f} А, а батарея "
                    f"рассчитана на ~{imax:.1f} А",
                    "a battery with a higher C rating",
                    "батарея с большим C-рейтингом",
                )
            )
    elif nominal.hover_current_a > imax:
        out.append(
            _c(
                "fail",
                "battery",
                f"hover draws {nominal.hover_current_a:.1f} A, the battery is good for ~{imax:.1f} A",
                f"в висении ток {nominal.hover_current_a:.1f} А, а батарея рассчитана на ~{imax:.1f} А",
                "a battery with a higher C rating",
                "батарея с большим C-рейтингом",
            )
        )
    elif nominal.max_current_a > BATTERY_OVERLOAD * imax:
        out.append(
            _c(
                "fail",
                "battery",
                f"full throttle draws {nominal.max_current_a:.1f} A, {nominal.max_current_a / imax:.1f}x "
                f"the ~{imax:.0f} A the pack really gives: it puffs, and a punctured LiPo burns",
                f"на полном газе ток {nominal.max_current_a:.1f} А — в {nominal.max_current_a / imax:.1f} раза "
                f"больше ~{imax:.0f} А, которые батарея реально отдаёт: она вздуется, а пробитая LiPo горит",
                "a bigger pack (more mAh) or a higher real C rating, or smaller props",
                "батарея ёмче (больше мА·ч) или с большим реальным C, или винты меньше",
            )
        )
    elif nominal.max_current_a > imax:
        out.append(
            _c(
                "warn",
                "battery",
                f"full throttle draws {nominal.max_current_a:.1f} A > battery ~{imax:.1f} A",
                f"на полном газе ток {nominal.max_current_a:.1f} А > ~{imax:.1f} А батареи",
                "short bursts only, or a higher C rating",
                "только короткие рывки, или больше C",
            )
        )
    else:
        out.append(
            _c(
                "ok",
                "battery",
                f"battery current OK ({nominal.max_current_a:.1f} A max of ~{imax:.0f} A)",
                f"ток батареи в норме ({nominal.max_current_a:.1f} А макс. из ~{imax:.0f} А)",
            )
        )
    if "c_derated" in notes:
        out.append(
            _c(
                "info",
                "battery",
                f"{b.c_rating:g}C on the label is a sales figure: counted as "
                f"{parts.LIPO_REAL_C_MAX:g}C (~{imax:.0f} A), what such packs give on a test",
                f"{b.c_rating:g}C на этикетке — рекламная цифра: считаю "
                f"{parts.LIPO_REAL_C_MAX:g}C (~{imax:.0f} А), столько такие батареи дают на тесте",
                "a pack's real current: its internal resistance on a charger (IR reading)",
                "реальный ток батареи видно по её сопротивлению на зарядке (IR)",
            )
        )
    floor = SAG_DEEP_V[b.chemistry]
    if nominal.thrust_to_weight >= 1.0 and nominal.full_cell_v < floor:
        # A warning, not a fail: a 1S micro punching out in the cold dips this low for a
        # moment and flies on; held there, the cells age fast. Brownouts are checked apart.
        out.append(
            _c(
                "warn",
                "battery",
                f"a full pack sags to {nominal.full_cell_v:.2f} V/cell at full throttle: "
                f"held below {floor:g} V the cells age fast, and on a half-empty pack it goes lower",
                f"полная батарея на полном газе проседает до {nominal.full_cell_v:.2f} В на банку: "
                f"если держать ниже {floor:g} В, банки быстро стареют, а на полупустой будет ещё ниже",
                "a pack with lower resistance (bigger, higher real C) or smaller props",
                "батарея с меньшим сопротивлением (ёмче, с большим реальным C) или винты меньше",
            )
        )
    elif nominal.thrust_to_weight >= 1.0 and nominal.full_cell_v < EMPTY_V[b.chemistry]:
        out.append(
            _c(
                "warn",
                "battery",
                f"heavy sag at full throttle: {nominal.full_cell_v:.2f} V/cell on a full pack",
                f"сильная просадка на полном газе: {nominal.full_cell_v:.2f} В на банку у полной батареи",
                "the pack is near its limit; punch-outs on a half-empty pack go lower",
                "батарея на пределе; рывки на полупустой просядут ещё ниже",
            )
        )
    return out


def _motor_current(asm: Assembly, nominal: Performance) -> list[Check]:
    """Full throttle against the motor's own rating (A2212-class: 12-13 A for 60 s)."""
    rating = asm.spec.motor.max_current_a
    i = nominal.max_motor_current_a
    if nominal.thrust_to_weight < 1.0:
        return []
    if rating is None:
        return [
            _c(
                "info",
                "motor",
                f"motor current rating not given: full throttle draws {i:.1f} A per motor",
                f"допустимый ток мотора не указан: на полном газе {i:.1f} А на мотор",
                "give motor.max_current_a from the listing to check it",
                "укажите motor.max_current_a из описания, чтобы проверить",
            )
        ]
    if i > MOTOR_OVERLOAD * rating:
        return [
            _c(
                "fail",
                "motor",
                f"full throttle draws {i:.1f} A per motor, {i / rating:.1f}x its {rating:g} A "
                "rating: it burns in the first long climb",
                f"на полном газе {i:.1f} А на мотор — в {i / rating:.1f} раза больше его "
                f"{rating:g} А: сгорит при первом долгом подъёме",
                "smaller or lower-pitch props, fewer cells, or a motor rated for it",
                "винты меньше или с меньшим шагом, меньше банок, или мотор на такой ток",
            )
        ]
    if i > rating:
        return [
            _c(
                "warn",
                "motor",
                f"full throttle draws {i:.1f} A per motor > its {rating:g} A rating",
                f"на полном газе {i:.1f} А на мотор > его {rating:g} А",
                "full throttle in short bursts only",
                "полный газ только короткими рывками",
            )
        ]
    return [
        _c(
            "ok",
            "motor",
            f"motor current OK ({i:.1f} A at full throttle, rated {rating:g} A)",
            f"ток мотора в норме ({i:.1f} А на полном газе, допустимо {rating:g} А)",
        )
    ]


def _flight(asm: Assembly, nominal: Performance, sp: Spreads) -> list[Check]:
    out = []
    tw = sp.thrust_to_weight
    if nominal.thrust_to_weight < 1.0:
        out.append(
            _c(
                "fail",
                "thrust",
                f"thrust-to-weight {nominal.thrust_to_weight:.2f}: it will not lift off",
                f"тяговооружённость {nominal.thrust_to_weight:.2f}: не оторвётся от земли",
                "lighter build, bigger props / stronger motors, or more cells",
                "легче сборка, больше винты или сильнее моторы, или больше банок",
            )
        )
    elif nominal.thrust_to_weight < 1.4 or tw.p10 < 1.2:
        out.append(
            _c(
                "fail",
                "thrust",
                f"thrust-to-weight {nominal.thrust_to_weight:.2f} (range {tw.p10:.2f}-{tw.p90:.2f}): "
                "it may lift off but has no margin to stay level",
                f"тяговооружённость {nominal.thrust_to_weight:.2f} (разброс {tw.p10:.2f}-{tw.p90:.2f}): "
                "может оторваться, но запаса на удержание горизонта нет",
                "aim for >= 2",
                "цель — 2 и больше",
            )
        )
    elif nominal.thrust_to_weight < 2.0 or tw.p10 < 1.6:
        out.append(
            _c(
                "warn",
                "thrust",
                f"thrust-to-weight {nominal.thrust_to_weight:.2f} (range {tw.p10:.2f}-{tw.p90:.2f}): sluggish",
                f"тяговооружённость {nominal.thrust_to_weight:.2f} (разброс {tw.p10:.2f}-{tw.p90:.2f}): вяло, "
                "мало запаса на ветер и манёвры",
            )
        )
    else:
        out.append(
            _c(
                "ok",
                "thrust",
                f"thrust-to-weight {nominal.thrust_to_weight:.2f} (range {tw.p10:.2f}-{tw.p90:.2f})",
                f"тяговооружённость {nominal.thrust_to_weight:.2f} (разброс {tw.p10:.2f}-{tw.p90:.2f})",
            )
        )
    ft = sp.flight_time_min
    if nominal.flight_time_min < 2.0 and nominal.thrust_to_weight >= 1.0:
        out.append(
            _c(
                "warn",
                "endurance",
                f"hover only ~{nominal.flight_time_min:.1f} min",
                f"висение всего ~{nominal.flight_time_min:.1f} мин",
            )
        )
    if nominal.hover_motor_c > 110:
        out.append(
            _c(
                "fail",
                "thermal",
                f"motors reach ~{nominal.hover_motor_c:.0f} C in a hover",
                f"моторы в висении греются до ~{nominal.hover_motor_c:.0f} °C",
                "bigger motors or less weight",
                "моторы крупнее или меньше вес",
            )
        )
    elif nominal.hover_motor_c > 90:
        out.append(
            _c(
                "warn",
                "thermal",
                f"motors run hot in a hover (~{nominal.hover_motor_c:.0f} C)",
                f"моторы горячие в висении (~{nominal.hover_motor_c:.0f} °C)",
            )
        )
    t_fail = nominal.full_time_to_fail_s
    if math.isfinite(t_fail) and t_fail < BURN_FAIL_S:
        out.append(
            _c(
                "fail",
                "thermal",
                f"full throttle burns a motor / driver after ~{t_fail:.0f} s (or a driver shuts "
                "itself down: a motor stops in the air)",
                f"полный газ сжигает мотор или драйвер за ~{t_fail:.0f} с (или драйвер отключается "
                "сам: мотор встаёт в воздухе)",
                "a stronger motor / driver, or smaller props",
                "мотор или драйвер мощнее, или винты меньше",
            )
        )
    elif math.isfinite(t_fail) and t_fail < BURN_WARN_S:
        out.append(
            _c(
                "warn",
                "thermal",
                f"sustained full throttle burns a motor / driver after ~{t_fail:.0f} s",
                f"полный газ дольше ~{t_fail:.0f} с сжигает мотор или драйвер",
            )
        )
    rated_v = asm.facts.get("motor_rated_v")
    pack_v = asm.spec.battery.cells * 3.7
    if rated_v and pack_v > 1.3 * rated_v:
        out.append(
            _c(
                "fail",
                "motor",
                f"{rated_v:g} V motors on a {pack_v:.1f} V pack: ~{(pack_v / rated_v) ** 2:.0f}x the power, they burn",
                f"моторы на {rated_v:g} В от батареи {pack_v:.1f} В: мощность в ~{(pack_v / rated_v) ** 2:.0f} раза "
                "больше, сгорят",
                "a pack matching the motors' voltage",
                "батарея под напряжение моторов",
            )
        )
    del ft
    return out


def _sensors(asm: Assembly) -> list[Check]:
    c, out = asm.spec.controller, []
    if c.imu == "none":
        return [
            _c(
                "fail",
                "sensors",
                "no IMU: the controller cannot know its tilt, it cannot fly",
                "нет IMU (гироскоп + акселерометр): контроллер не знает наклон, летать нельзя",
                "an MPU6050 / MPU6500 / ICM42688 board",
                "плата MPU6050 / MPU6500 / ICM42688",
            )
        ]
    if c.optical_flow and c.rangefinder_max_m <= 0:
        out.append(
            _c(
                "fail",
                "sensors",
                "optical flow needs a rangefinder to scale it",
                "оптическому потоку нужен дальномер (без высоты скорость не посчитать)",
                "a ToF rangefinder (VL53L1X)",
                "ToF-дальномер (VL53L1X)",
            )
        )
    if not (c.baro or c.rangefinder_max_m > 0):
        out.append(
            _c(
                "info",
                "sensors",
                "no barometer / rangefinder: you hold the height yourself (ANGLE mode)",
                "нет барометра или дальномера: высоту держите сами газом (режим ANGLE), "
                "автовзлёта и автопосадки нет",
                "a BMP280 barometer (1 g) gives altitude hold",
                "барометр BMP280 (1 г) даст удержание высоты",
            )
        )
    elif not c.baro:
        out.append(
            _c(
                "info",
                "sensors",
                f"no barometer: altitude hold works only below the rangefinder's "
                f"{c.rangefinder_max_m:g} m; higher up the height drifts (accelerometer only)",
                f"нет барометра: высота держится только ниже {c.rangefinder_max_m:g} м "
                "(предел дальномера); выше она уплывает (только акселерометр)",
                "a BMP280 barometer (1 g) for altitude hold higher up",
                "барометр BMP280 (1 г) для удержания высоты выше",
            )
        )
    if not (c.gps or c.optical_flow):
        out.append(
            _c(
                "info",
                "sensors",
                "no GPS / optical flow: no position hold, it drifts with the air",
                "нет GPS или оптического потока: позицию не держит, сносит потоком воздуха",
            )
        )
    if c.imu == "mpu6050" and not c.soft_mounted:
        out.append(
            _c(
                "warn",
                "sensors",
                "hard-mounted MPU6050: prop vibration adds noise to the tilt estimate",
                "MPU6050 закреплён жёстко: вибрация винтов шумит в оценке наклона",
                "soft-mount the board (foam / rubber), balance props",
                "поставьте плату на виброразвязку (поролон, резина), отбалансируйте винты",
            )
        )
    return out


def _firmware(asm: Assembly) -> list[Check]:
    brushed = asm.spec.motor.type == "brushed"
    # What the board runs (ESP-Drone: brushed quads on ESP32 / S2 / S3 boards; esp-fc: both).
    drone = "ESP-Drone" in asm.board.firmware
    esp_fc = next((f.strip() for f in asm.board.firmware.split(",") if "esp-fc" in f), "esp-fc")
    if brushed:
        fw = f"ESP-Drone or {esp_fc}" if drone else esp_fc
    else:
        fw = f"{esp_fc} (PWM / OneShot / DShot ESCs)"
    out = [_c("info", "firmware", f"firmware: {fw}", f"прошивка: {fw}")]
    if asm.n_motors != 4:
        out.append(
            _c(
                "warn",
                "firmware",
                f"{asm.n_motors} motors: ESP-Drone flies quads only; check esp-fc's mixer",
                f"{asm.n_motors} моторов: ESP-Drone умеет только квадро; проверьте микшер esp-fc",
            )
        )
    return out


def _estimates(asm: Assembly) -> list[Check]:
    big = [(k, e) for k, e in asm.est.items() if e.rel >= 0.3]
    if not big:
        return []
    names_en = ", ".join(k for k, _ in big)
    return [
        _c(
            "info",
            "accuracy",
            f"estimated, not given (+-30 % or more): {names_en}",
            f"оценено, а не задано (±30 % и больше): {names_en}",
            "weigh parts and add listing numbers to narrow the range",
            "взвесьте детали и впишите цифры из листинга, чтобы сузить разброс",
        )
    ]


def _load(nominal: Performance) -> list[Check]:
    extra = nominal.load_factor - 1.0
    if extra <= 0.05:
        return []
    return [
        _c(
            "warn",
            "layout",
            f"uneven load: the busiest motor lifts {extra:.0%} more than the average, so it "
            "runs out of thrust first (thrust-to-weight counts that); the hover current and "
            "time assume an even load and are optimistic",
            f"неравная нагрузка: самый нагруженный мотор тянет на {extra:.0%} больше среднего и "
            "первым упирается в предел (тяговооружённость это учитывает); ток и время висения "
            "посчитаны для равной нагрузки и завышены",
            "put the centre of mass in the middle of the motors (move the battery)",
            "сдвиньте центр масс в середину между моторами (переложите батарею)",
        )
    ]


def run_checks(
    asm: Assembly,
    cfg: DroneConfig,
    nominal: Performance,
    spreads: Spreads,
    flight: FlightResult | None = None,
    ambient_c: float = 25.0,
) -> list[Check]:
    checks = (
        _structure(asm, cfg)
        + _sensors(asm)
        + _driver(asm, nominal)
        + _power(asm, cfg, nominal, ambient_c)
        + _load(nominal)
        + _battery(asm, nominal, spreads)
        + _motor_current(asm, nominal)
        + _flight(asm, nominal, spreads)
        + _firmware(asm)
        + _estimates(asm)
    )
    if flight is not None:
        if flight.passed:
            checks.append(
                _c(
                    "ok",
                    "test flight",
                    f"test flight passed ({flight.mode}): hover tilt +-{flight.hover_tilt_std_deg:.1f} deg, also on a half-drained pack",
                    f"тестовый полёт пройден ({flight.mode}): наклон в висении ±{flight.hover_tilt_std_deg:.1f}°, и на полуразряженной батарее",
                )
            )
        else:
            problems = "; ".join(flight.problems)
            checks.append(
                _c(
                    "fail",
                    "test flight",
                    f"test flight failed: {problems}",
                    f"тестовый полёт не пройден: {problems}",
                )
            )
    order = {lv: i for i, lv in enumerate(LEVELS)}
    return sorted(checks, key=lambda c: order[c.level])


def verdict(checks: list[Check]) -> str:
    if any(c.level == "fail" for c in checks):
        return "fail"
    if any(c.level == "warn" for c in checks):
        return "warn"
    return "ok"


__all__ = ["Check", "G", "parts", "run_checks", "verdict"]

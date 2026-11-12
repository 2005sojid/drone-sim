"""The constructor's report: verdict, checks with fixes, expected numbers with ranges,
mass budget and a shopping list by characteristics. English or Russian."""

from __future__ import annotations

import math

from drone_sim.build import parts
from drone_sim.build.analysis import FlightResult, Spread, Spreads
from drone_sim.build.assemble import Assembly
from drone_sim.build.checks import Check, verdict
from drone_sim.calc import Performance
from drone_sim.config import DroneConfig

ICON = {"fail": "X", "warn": "!", "info": "i", "ok": "+"}


def _t(lang: str, en: str, ru: str) -> str:
    return ru if lang == "ru" else en


def _rng(s: Spread, fmt: str = "{:.1f}", scale: float = 1.0) -> str:
    if not math.isfinite(s.p10):
        return "-"
    return f"{fmt.format(s.p10 * scale)}-{fmt.format(s.p90 * scale)}"


def shopping_list(asm: Assembly, lang: str, nominal: Performance | None = None) -> list[str]:
    s, n, t = asm.spec, asm.n_motors, (lambda en, ru: _t(lang, en, ru))
    m, p, b, drv = s.motor, s.propeller, s.battery, asm.driver
    lines = []
    if m.type == "brushed":
        lines.append(
            t(
                f"{n} x coreless motor {m.size or ''} {m.voltage_v or ''} V, ~{m.no_load_rpm or 0:,.0f} rpm "
                f"no-load (half CW, half CCW: red/blue or white/black leads)",
                f"{n} x коллекторный мотор {m.size or ''} {m.voltage_v or ''} В, ~{m.no_load_rpm or 0:,.0f} об/мин "
                f"без нагрузки (половина CW, половина CCW: красный/синий или белый/чёрный провода)",
            )
        )
    else:
        lines.append(
            t(
                f"{n} x brushless motor {m.size or ''} {m.kv:g} KV (+ prop adapters)",
                f"{n} x бесколлекторный мотор {m.size or ''} {m.kv:g} KV (+ крепления винтов)",
            )
        )
    size = p.size or f"{p.diameter_mm:g} mm"
    lines.append(
        t(
            f"{n // 2} pairs of props {size}, {p.blades} blades, CW + CCW (+ spares: they break)",
            f"{n // 2} пары винтов {size}, {p.blades} лопасти, CW + CCW (+ запасные: ломаются)",
        )
    )
    if drv.kind == "mosfet":
        lines.append(
            t(
                f"{n} x logic-level N-MOSFET: Vgs(th) max <= 1.5 V, Rds(on) <= 50 mOhm at 2.5 V, "
                f">= {asm.facts.get('mosfet_rating_a', 3)} A continuous (AO3400 / SI2302 class) + {n} Schottky diodes "
                "(SS14 / 1N5819) + 10 kOhm gate pull-downs + 47-100 Ohm gate resistors",
                f"{n} x логический N-MOSFET: Vgs(th) max <= 1,5 В, Rds(on) <= 50 мОм при 2,5 В, "
                f">= {asm.facts.get('mosfet_rating_a', 3)} А длительно (класс AO3400 / SI2302) + {n} диода Шоттки "
                "(SS14 / 1N5819) + подтяжки затвора 10 кОм к земле + резисторы в затвор 47-100 Ом",
            )
        )
        lines.append(
            t(
                "(set the motor PWM to 16-32 kHz, ESP32 LEDC at 10-11 bits: Arduino's ~1 kHz "
                "default whines and ripples the motor current)",
                "(ШИМ моторов 16-32 кГц, LEDC в ESP32 на 10-11 бит: ~1 кГц по умолчанию в "
                "Arduino пищит и даёт пульсации тока мотора)",
            )
        )
    elif drv.kind == "h_bridge":
        lines.append(t(f"motor drivers: {drv.label}", f"драйверы моторов: {drv.label}"))
    else:
        cells = f"{drv.cells[0]}-{drv.cells[1]}S" if drv.cells else ""
        amps = f"{drv.max_current_a:g}" if drv.max_current_a else "?"
        lines.append(
            t(
                f"{n} x ESC {amps} A {cells} ({drv.label})",
                f"{n} x ESC {amps} А {cells} ({drv.label})",
            )
        )
    if b.chemistry == "lipo":
        c = f"{b.c_rating:g}C" if b.c_rating else t("C rating >= 20C", "C-рейтинг >= 20C")
        cap = b.capacity_mah * b.parallel
        if b.cells == 1:
            # TP4056: I = 1200 / R_PROG(kOhm) mA [DS]; modules ship with 1.2 k = 1 A.
            r_prog = 1200 / min(cap, 1000)
            charger_en = (
                f"a TP4056 module with the DW01 protection chip, its R_PROG changed to "
                f"~{r_prog:.1f} kOhm for {min(cap, 1000):.0f} mA (1C; modules come set to 1 A)"
            )
            charger_ru = (
                f"модуль TP4056 с защитой DW01, R_PROG заменить на ~{r_prog:.1f} кОм "
                f"для {min(cap, 1000):.0f} мА (1C; модули продаются на 1 А)"
            )
        else:
            charger_en = (
                f"a balance charger for {b.cells}S, charging at 1C ({cap / 1000:.1f} A) or less"
            )
            charger_ru = (
                f"зарядка с балансиром для {b.cells}S, ток 1C ({cap / 1000:.1f} А) или меньше"
            )
        lines.append(
            t(
                f"LiPo {b.cells}S {cap:g} mAh {c} (+ {charger_en}; a LiPo bag)",
                f"LiPo {b.cells}S {cap:g} мА·ч {c} (+ {charger_ru}; сумка для LiPo)",
            )
        )
    else:
        lines.append(
            t(
                f"{b.cells * b.parallel} x Li-ion {b.cell_size} {b.cells}S{b.parallel}P, high-drain (rated in amps), "
                "real brand + holder or spot-welded pack",
                f"{b.cells * b.parallel} x Li-ion {b.cell_size} {b.cells}S{b.parallel}P, токоотдачные (ток указан в амперах), "
                "фирменные + держатель или сваренная сборка",
            )
        )
    c = s.controller
    lines.append(t(f"flight controller: {asm.board.label}", f"контроллер: {asm.board.label}"))
    lines.append(t(f"IMU: {c.imu}", f"IMU (гироскоп+акселерометр): {c.imu}"))
    lines.append(
        t(
            f"3.3 V regulator: {asm.regulator.label}"
            + (" (on the board)" if c.regulator is None else ""),
            f"стабилизатор 3,3 В: {asm.regulator.label}"
            + (" (на плате)" if c.regulator is None else ""),
        )
    )
    if c.capacitor_uf:
        lines.append(t(f"{c.capacitor_uf:g} uF capacitor", f"конденсатор {c.capacitor_uf:g} мкФ"))
    if c.baro:
        lines.append(t("barometer (BMP280 class)", "барометр (класс BMP280)"))
    for e in s.extras:
        lines.append(e.name)
    top, bottom = parts.divider_kohm(b.cells)
    adc = dict(asm.board.pins).get("battery voltage (ADC1)")
    lines.append(
        t(
            f"battery-voltage divider: {top} k + {bottom} k (+ 100 nF across the {bottom} k) to "
            f"{'GPIO' + adc if adc else 'an ADC1 pin'}: without it nothing warns of an empty pack",
            f"делитель напряжения батареи: {top} к + {bottom} к (+ 100 нФ параллельно {bottom} к) на "
            f"{'GPIO' + adc if adc else 'вывод ADC1'}: без него о пустой батарее ничто не предупредит",
        )
    )
    if nominal is not None and nominal.thrust_to_weight >= 1.0:
        main = parts.connector_for(nominal.hover_current_a, nominal.max_current_a)
        awg = parts.wire_awg(nominal.hover_current_a, nominal.max_current_a)
        per = nominal.max_motor_current_a
        awg_m = parts.wire_awg(nominal.hover_current_a / n, per)
        if main == "XT30" and b.cells == 1:
            main = t(
                "XT30 (or the lighter BT2.0 made for 1S)", "XT30 (или более лёгкий BT2.0 для 1S)"
            )
        lines.append(
            t(
                f"battery connector: {main or 'two XT90s / bolted'} "
                f"(hover {nominal.hover_current_a:.1f} A, full throttle {nominal.max_current_a:.0f} A); "
                f"main leads {awg} AWG, motor / driver leads {awg_m} AWG, silicone wire",
                f"разъём батареи: {main or 'два XT90 или на болтах'} "
                f"(висение {nominal.hover_current_a:.1f} А, полный газ {nominal.max_current_a:.0f} А); "
                f"силовые провода {awg} AWG, к моторам и драйверам {awg_m} AWG, в силиконе",
            )
        )
    # Rated ~2x the full pack for the spikes (a 35 V part on 6S, 25.2 V, was thin).
    v_cap = next(
        v for v in (16, 25, 35, 50, 63, 100, 160) if v >= 1.9 * parts.CELL_FULL_V * b.cells
    )
    lines.append(
        t(
            f"a low-ESR capacitor at the drivers' power input ({'470' if drv.kind == 'esc' else '220'} uF, "
            f">= {v_cap} V): it soaks up the switching spikes",
            f"конденсатор с низким ESR на входе питания драйверов ({'470' if drv.kind == 'esc' else '220'} мкФ, "
            f">= {v_cap} В): гасит выбросы от переключений",
        )
    )
    lines.append(
        t(
            "a smoke stopper or a fuse for the first power-up; solder, a scale to weigh everything",
            "«стоп-дым» (smoke stopper) или предохранитель на первое включение; припой, весы, "
            "чтобы всё взвесить",
        )
    )
    return lines


def pin_map(asm: Assembly, lang: str) -> list[str]:
    """Which ESP32 pins for what, and which to keep free (from the datasheets)."""
    board, t = asm.board, (lambda en, ru: _t(lang, en, ru))
    if not board.pins:
        return []
    L = ["", t(f"Pin map for the {board.label} (from Espressif's datasheets; check it against "
               "your board's pinout - not tried on a board yet)",
               f"Выводы для {board.label} (по даташитам Espressif; сверьте с распиновкой своей "
               "платы — на плате ещё не проверялось)")]  # fmt: skip
    names_ru = {"motors": "моторы", "IMU I2C SDA / SCL": "IMU, I2C SDA / SCL",
                "battery voltage (ADC1)": "напряжение батареи (ADC1)"}  # fmt: skip
    for role, gpio in board.pins:
        name = names_ru.get(role, role.replace("receiver", "приёмник")) if lang == "ru" else role
        L.append(f"  {name:<34} GPIO {gpio}")
    for gpio, why in board.avoid:
        en, ru = parts.PIN_REASONS[why]
        verb_en = "for inputs only" if why == "input_only" else "keep free"
        verb_ru = "только для входов" if why == "input_only" else "не занимать"
        L.append("  " + t(f"{verb_en}: GPIO {gpio} - {en}", f"{verb_ru}: GPIO {gpio} — {ru}"))
    return L


def safety(asm: Assembly, lang: str) -> list[str]:
    """What to do before the first power-up and with the LiPo (docs/build-safely.md)."""
    t = lambda en, ru: _t(lang, en, ru)  # noqa: E731
    b, c = asm.spec.battery, asm.spec.controller
    L = ["", t("Before the first power-up (docs/build-safely.md)",
               "Перед первым включением (docs/build-safely.ru.md)")]  # fmt: skip
    items = [
        t("props OFF until the motor directions, the ESC calibration and the failsafe are checked",
          "винты СНЯТЫ, пока не проверены направления моторов, калибровка ESC и failsafe"),
        t("the first power-up through a smoke stopper or a fuse; a hand on the plug",
          "первое включение через «стоп-дым» или предохранитель, рука на разъёме"),
        t("the board from USB or from the battery, never both at once (USB back-feeds the pack)",
          "плата от USB или от батареи, не от обоих сразу (USB подаёт напряжение в батарею)"),
    ]  # fmt: skip
    if c.powered_from == "bec":
        items.append(t("only one ESC's red BEC wire to the board: pull the red wire out of the "
                       "other ESCs' signal plugs",
                       "к плате — красный провод BEC только одного ESC: у остальных ESC красный "
                       "провод из сигнального разъёма вынуть"))  # fmt: skip
    if b.chemistry == "lipo":
        items += [
            t("LiPo: charge at 1C or less, never unattended, in a LiPo bag on a non-flammable "
              "surface; store at 3.8 V per cell; land at 3.5 V per cell under load; a puffed or "
              "punctured pack is retired",
              "LiPo: заряжать током 1C или меньше, не оставлять без присмотра, в сумке для LiPo "
              "на негорючей поверхности; хранить при 3,8 В на банку; садиться при 3,5 В на банку "
              "под нагрузкой; вздутую или пробитую батарею — в утиль"),
        ]  # fmt: skip
    items.append(t("the first hover tied down or in a net, nobody in the prop plane, eyes protected",
                   "первое висение на привязи или в сетке, никого в плоскости винтов, очки"))  # fmt: skip
    return L + [f"  - {s}" for s in items]


def _numbers(nominal: Performance, sp: Spreads, t) -> list[str]:
    return [
        "",
        t(
            f"Expected numbers (nominal; 10-90 % range over {sp.samples} draws of the estimated values)",
            f"Ожидаемые цифры (номинал; разброс 10-90 % по {sp.samples} вариантам оценённых величин)",
        ),
        f"  {t('all-up mass', 'полная масса'):<30} {nominal.mass_kg * 1000:7.0f} g   ({_rng(sp.mass_g, '{:.0f}')})",
        f"  {t('thrust-to-weight', 'тяговооружённость'):<30} {nominal.thrust_to_weight:7.2f}     ({_rng(sp.thrust_to_weight, '{:.2f}')})",
        f"  {t('hover throttle', 'газ висения'):<30} {nominal.hover_throttle * 100:7.0f} %   ({_rng(sp.hover_throttle, '{:.0f}', 100)})",
        f"  {t('hover power', 'мощность висения'):<30} {nominal.hover_power_w:7.1f} W   ({_rng(sp.hover_power_w)})",
        f"  {t('hover current', 'ток висения'):<30} {nominal.hover_current_a:7.2f} A   ({_rng(sp.hover_current_a, '{:.2f}')})",
        f"  {t('full-throttle current', 'ток на полном газе'):<30} {nominal.max_current_a:7.1f} A   ({_rng(sp.max_current_a)})",
        f"  {t('hover flight time', 'время висения'):<30} {nominal.flight_time_min:7.1f} min ({_rng(sp.flight_time_min)})",
        f"  {t('motor temp. in hover', 'температура мотора в висении'):<30} {nominal.hover_motor_c:7.0f} C   ({_rng(sp.hover_motor_c, '{:.0f}')})",
        t(
            "  Real flights are shorter than a hover: manoeuvres and wind take ~20-30 % more power.",
            "  В реальном полёте время меньше висения: манёвры и ветер берут на ~20-30 % больше мощности.",
        ),
    ]


def format_build_report(
    asm: Assembly,
    cfg: DroneConfig,
    nominal: Performance,
    spreads: Spreads,
    checks: list[Check],
    flight: FlightResult | None,
    lang: str = "en",
    profile_path: str | None = None,
) -> str:
    t = lambda en, ru: _t(lang, en, ru)  # noqa: E731
    v = verdict(checks)
    head = {
        "fail": t(
            "WILL NOT WORK as specified - see the X items",
            "НЕ ЗАРАБОТАЕТ в таком виде — см. пункты X",
        ),
        "warn": t("WILL FLY, with caveats (! items)", "ПОЛЕТИТ, но с оговорками (пункты !)"),
        "ok": t("WILL FLY", "ПОЛЕТИТ"),
    }[v]
    L = [f"{asm.spec.name}: {head}", ""]
    L.append(t("Checks", "Проверки"))
    for c in checks:
        msg, fix = c.text(lang)
        L.append(f"  [{ICON[c.level]}] {msg}")
        if fix and c.level in ("fail", "warn", "info"):
            L.append(f"        -> {fix}")
    sp = spreads
    if nominal.thrust_to_weight < 1.0:
        L += [
            "",
            t(
                "Expected numbers: none - it cannot hover (thrust below weight)",
                "Ожидаемые цифры: нет — висеть не может (тяга меньше веса)",
            ),
            f"  {t('all-up mass', 'полная масса'):<30} {nominal.mass_kg * 1000:7.0f} g",
            f"  {t('thrust-to-weight', 'тяговооружённость'):<30} {nominal.thrust_to_weight:7.2f}",
        ]
    else:
        L += _numbers(nominal, sp, t)
    if flight is not None:
        L += [
            "",
            t(
                f"Test flight in the simulator ({flight.mode})",
                f"Тестовый полёт в симуляторе ({flight.mode})",
            ),
            f"  {t('result', 'итог'):<30} {t('passed', 'пройден') if flight.passed else t('FAILED', 'НЕ ПРОЙДЕН')}",
            f"  {t('hover tilt wobble', 'качание в висении'):<30} ±{flight.hover_tilt_std_deg:.1f}°",
            f"  {t('lowest battery voltage', 'мин. напряжение батареи'):<30} {flight.min_voltage:.2f} V  "
            + t(
                "(incl. a hover on a half-drained pack)",
                "(включая висение на полуразряженной батарее)",
            ),
            f"  {t('brownout resets', 'перезагрузок контроллера'):<30} {flight.brownouts}",
        ]
        if flight.problems:
            L.append(f"  {t('problems', 'проблемы'):<30} " + "; ".join(flight.problems))
    L += ["", t("Mass budget", "Бюджет массы")]
    for name, grams in cfg.mass_breakdown_g():
        if grams > 0:
            L.append(f"  {name:<52} {grams:7.1f} g")
    L += [
        "",
        t(
            "Estimated values (weigh / look up to make the ranges narrower)",
            "Оценённые величины (взвесьте или найдите, чтобы сузить разброс)",
        ),
    ]
    for key, e in asm.est.items():
        if not e.given:
            L.append(f"  {key:<22} {e.value:10.4g}  ±{e.rel * 100:.0f} %  {e.note}")
    L += ["", t("Shopping list (by characteristics)", "Список покупок (по характеристикам)")]
    L += [f"  - {line}" for line in shopping_list(asm, lang, nominal)]
    L += pin_map(asm, lang)
    L += safety(asm, lang)
    if profile_path:
        L += [
            "",
            t(
                f"Simulator profile written: {profile_path}",
                f"Профиль для симулятора записан: {profile_path}",
            ),
            t(
                f"  fly it: drone-sim fly {profile_path}",
                f"  полетать: drone-sim fly {profile_path}",
            ),
        ]
    return "\n".join(L)

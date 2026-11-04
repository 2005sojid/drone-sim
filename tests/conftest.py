import pytest

from drone_sim.config import list_profiles, load_profile

PROFILES = list_profiles()


@pytest.fixture(params=PROFILES)
def profile_name(request) -> str:
    return request.param


@pytest.fixture
def cfg(profile_name):
    return load_profile(profile_name)

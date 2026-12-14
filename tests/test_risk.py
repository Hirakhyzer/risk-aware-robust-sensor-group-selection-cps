import numpy as np
import pytest
from robust_sensing.benchmarks import benchmark
from robust_sensing.risk import InformationModel, cvar
from robust_sensing.model import Sensor, Group, Scenario, Problem


def test_fractional_cvar_tail():
    assert cvar([1, 4, 10], [.75, .20, .05], .9) == pytest.approx(7)
    assert cvar([1, 4, 10], [.75, .20, .05], 0) == pytest.approx(2.05)
    assert cvar([1, 4, 10], [.75, .20, .05], .99) == pytest.approx(10)


@pytest.mark.parametrize("alpha", [-1, 1, np.nan, True])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        cvar([1], [1], alpha)


def test_information_matches_scalar_closed_form_and_outage_prior():
    sensor = Sensor("s", (1,), .5, 1)
    problem = Problem((sensor,), (Group("g", ("s",)),),
                      (Scenario("normal", .8, [[1]]), Scenario("loss", .2, [[1]], ("s",))),
                      [[2]], 3, 1)
    model = InformationModel(problem, .9)
    ev = model.evaluate(("s",))
    assert ev.losses == pytest.approx((1/(.5+6), 2))
    assert ev.observability_ranks == (1,0)
    assert ev.cvar_trace == pytest.approx(2)
    assert model.evaluate(()).losses == pytest.approx((2,2))


def test_overlapping_groups_pay_once_and_information_is_monotone():
    p = benchmark()
    names = p.sensor_union(("pair_0", "redundant_a"))
    assert len(names) == 3
    assert p.energy(names) == pytest.approx(.6+.75+.45)
    m = InformationModel(p)
    a, b = m.evaluate(("pressure",)), m.evaluate(names)
    assert all(y <= x + 1e-12 for x,y in zip(a.losses,b.losses))
    assert b.mean_trace <= b.cvar_trace <= b.worst_trace + 1e-12


def test_invalid_probability_and_nonpositive_covariance():
    p = benchmark()
    with pytest.raises(ValueError, match="sum"):
        Problem(p.sensors,p.groups,(p.scenarios[0],),p.prior_covariance,5,3)
    with pytest.raises(ValueError, match="positive definite"):
        Problem(p.sensors,p.groups,p.scenarios,np.zeros((3,3)),5,3)


def test_model_defensive_matrix_copy():
    A = np.eye(2)
    s = Scenario("a", 1, A)
    A[0,0] = 3
    assert s.A[0,0] == 1
    with pytest.raises(ValueError):
        s.A[0,0] = 4

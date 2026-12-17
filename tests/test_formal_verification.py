import pytest

z3 = pytest.importorskip("z3")


def test_z3_no_simultaneous_inv_bo_strict_and_boundary_counterexample() -> None:
    h, b, inv, bo, ss, safety, eps = z3.Reals("h b inv bo ss safety eps")
    cost_before = h * inv + b * bo + 3 * h * ss
    cost_after = h * (inv - eps) + b * (bo - eps) + 3 * h * (ss + eps)

    s_strict = z3.Solver()
    s_strict.add(h > 0, b > 2 * h, inv > 0, bo > 0, ss >= 0, safety >= 0, inv + ss >= safety)
    s_strict.add(eps == z3.If(inv < bo, inv, bo))
    s_strict.add(cost_after >= cost_before)
    assert s_strict.check() == z3.unsat

    s_boundary = z3.Solver()
    s_boundary.add(h > 0, b == 2 * h, inv > 0, bo > 0, ss >= 0, safety >= 0, inv + ss >= safety)
    s_boundary.add(eps == z3.If(inv < bo, inv, bo))
    s_boundary.add(cost_after == cost_before)
    assert s_boundary.check() == z3.sat


def test_z3_inventory_conservation_and_nonneg_shipped_units() -> None:
    T = 4
    init_inv, init_bo = z3.Reals("init_inv init_bo")
    arr = [z3.Real(f"arr_{t}") for t in range(T)]
    dem = [z3.Real(f"dem_{t}") for t in range(T)]
    inv = [z3.Real(f"inv_{t}") for t in range(T)]
    bo = [z3.Real(f"bo_{t}") for t in range(T)]

    s = z3.Solver()
    s.add(init_inv >= 0, init_bo >= 0, init_inv * init_bo == 0)
    for t in range(T):
        s.add(arr[t] >= 0, dem[t] >= 0, inv[t] >= 0, bo[t] >= 0, inv[t] * bo[t] == 0)
        prev_inv = init_inv if t == 0 else inv[t - 1]
        prev_bo = init_bo if t == 0 else bo[t - 1]
        s.add(inv[t] - bo[t] == prev_inv - prev_bo + arr[t] - dem[t])

    s.push()
    cum_arr = sum(arr)
    cum_dem = sum(dem)
    s.add(inv[T - 1] - bo[T - 1] != init_inv - init_bo + cum_arr - cum_dem)
    assert s.check() == z3.unsat
    s.pop()

    for t in range(T):
        prev_bo = init_bo if t == 0 else bo[t - 1]
        shipped_t = dem[t] + prev_bo - bo[t]
        s.push()
        s.add(shipped_t < 0)
        assert s.check() == z3.unsat
        s.pop()


def test_z3_big_m_pack_size_soundness_and_fractional_pack_interaction() -> None:
    need, cap_t, ps = z3.Reals("need cap_t ps")
    k = z3.Int("k")
    q = ps * z3.ToReal(k)

    s = z3.Solver()
    s.add(ps > 0, cap_t >= 0, need >= 0, k >= 0)
    s.add(q <= cap_t, q <= need)
    raw_m = z3.Real("raw_m")
    max_cap = z3.Real("max_cap")
    m_int = z3.Int("m_int")
    c_int = z3.Int("c_int")
    s.add(raw_m == ps * z3.ToReal(m_int), z3.ToReal(m_int - 1) * ps < need, need <= raw_m)
    s.add(max_cap == ps * z3.ToReal(c_int), max_cap <= cap_t, cap_t < ps * z3.ToReal(c_int + 1))
    s.add(z3.Or(q > raw_m, q > max_cap))
    assert s.check() == z3.unsat

    s_frac = z3.Solver()
    k2 = z3.Int("k2")
    q_frac = z3.RealVal("1.5") * z3.ToReal(k2)
    s_frac.add(k2 > 0, q_frac == z3.ToReal(z3.Int("q_int")), q_frac < 3)
    assert s_frac.check() == z3.unsat


def test_z3_baseline_zero_unit_cost_budget_counterexample() -> None:
    base_cost, p_mult, rem_wb = z3.Reals("base_cost p_mult rem_wb")
    unit_price = base_cost * p_mult
    s = z3.Solver()
    s.add(base_cost >= 0, p_mult > 0, rem_wb >= 0, unit_price == 0)
    assert s.check() == z3.sat


def test_z3_joint_replenishment_z_slack_when_fixed_cost_zero() -> None:
    delta, z, k_cost = z3.Reals("delta z k_cost")
    s = z3.Solver()
    s.add(delta == 0, z == 1, delta <= z, k_cost == 0, k_cost * z == 0)
    assert s.check() == z3.sat

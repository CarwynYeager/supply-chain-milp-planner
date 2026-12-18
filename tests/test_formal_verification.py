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


def test_z3_big_m_late_in_transit_counterexample_and_fix() -> None:
    d0, d1, d2, d3, it3, ss, init_inv, init_bo, moq = z3.Reals("d0 d1 d2 d3 it3 ss init_inv init_bo moq")
    s_old = z3.Solver()
    s_old.add(d0 == 50, d1 == 50, d2 == 10, d3 == 10, it3 == 200, ss == 0, init_inv == 0, init_bo == 0, moq == 0)
    old_need = (d0 + d1 + d2 + d3) + ss + init_bo - init_inv - it3
    old_suffix = d2 + d3 + ss + init_bo
    old_raw_m = z3.If(old_need >= old_suffix, old_need, old_suffix)
    q_needed = d0 + d1 + d2
    s_old.add(old_raw_m < q_needed)
    assert s_old.check() == z3.sat

    s_new = z3.Solver()
    s_new.add(d0 >= 0, d1 >= 0, d2 >= 0, d3 >= 0, it3 >= 0, ss >= 0, init_inv >= 0, init_bo >= 0, moq >= 0)
    early_it = z3.Reals("it0 it1 it2")
    s_new.add(early_it[0] >= 0, early_it[1] >= 0, early_it[2] >= 0)
    early_supply = init_inv + early_it[0] + early_it[1] + early_it[2]
    cum_def_2 = (d0 + d1 + d2 - early_it[0] - early_it[1] - early_it[2]) + ss + init_bo - init_inv
    cum_def_3 = (d0 + d1 + d2 + d3 - early_it[0] - early_it[1] - early_it[2] - it3) + ss + init_bo - init_inv
    net_req = z3.If(cum_def_2 >= cum_def_3, cum_def_2, cum_def_3)
    net_req = z3.If(net_req > 0, net_req, 0)
    suffix_req = d2 + d3 + ss + init_bo
    new_raw_m = z3.If(net_req >= suffix_req, net_req, suffix_req)
    new_raw_m = z3.If(new_raw_m >= moq, new_raw_m, moq)
    req_to_clear_at_t2 = (d0 + d1 + d2 + init_bo) - early_supply + ss
    s_new.add(new_raw_m < req_to_clear_at_t2)
    assert s_new.check() == z3.unsat


def test_z3_cv_origin_no_holdout_leakage() -> None:
    tw, h = z3.Ints("tw h")
    s_old = z3.Solver()
    s_old.add(tw >= 16, tw <= 19, h >= 4)
    old_val_h = 4
    old_orig = z3.If(16 >= tw - old_val_h, 16, tw - old_val_h)
    s_old.add(old_orig + old_val_h > tw)
    assert s_old.check() == z3.sat

    s_new = z3.Solver()
    s_new.add(tw >= 14, h >= 1)
    v_ge20 = z3.If((tw - 16) / 3 >= 4, (tw - 16) / 3, 4)
    val_h_ge20 = z3.If(h <= v_ge20, h, v_ge20)
    v_lt20 = z3.If(tw - 13 >= 1, tw - 13, 1)
    val_h_lt20 = z3.If(h <= v_lt20, h, v_lt20)
    val_h = z3.If(tw >= 20, val_h_ge20, val_h_lt20)
    min_tr_ge20 = z3.If(18 >= tw - 4 * val_h, 18, tw - 4 * val_h)
    min_tr_lt20 = z3.If(13 >= tw - val_h, 13, tw - val_h)
    min_tr = z3.If(tw >= 20, min_tr_ge20, min_tr_lt20)
    fallback_orig = z3.If(13 >= tw - val_h, 13, tw - val_h)
    orig = z3.If(min_tr <= tw - val_h, min_tr, fallback_orig)
    val_h_adj = z3.If(orig + val_h > tw, z3.If(1 >= tw - orig, 1, tw - orig), val_h)
    s_new.add(z3.Or(orig < 13, val_h_adj < 1, orig + val_h_adj > tw))
    assert s_new.check() == z3.unsat


def test_z3_pack_size_integer_orders_lcm_step() -> None:
    k_pack, q_int = z3.Ints("k_pack q_int")
    s = z3.Solver()
    s.add(k_pack > 0, q_int > 0, z3.RealVal("1.5") * z3.ToReal(k_pack) == z3.ToReal(q_int))
    s.push()
    s.add(q_int < 3)
    assert s.check() == z3.unsat
    s.pop()
    s.add(q_int % 3 != 0)
    assert s.check() == z3.unsat

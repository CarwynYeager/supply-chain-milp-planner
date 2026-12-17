theorem no_simultaneous_inv_bo_strict
    (h b inv bo ss eps : Int)
    (_hh : 0 < h)
    (hb : 2 * h < b)
    (heps : 0 < eps) :
    h * (inv - eps) + b * (bo - eps) + 3 * h * (ss + eps) < h * inv + b * bo + 3 * h * ss := by
  have h1 :
      h * (inv - eps) + b * (bo - eps) + 3 * h * (ss + eps)
      = h * inv + b * bo + 3 * h * ss + (2 * h - b) * eps := by
    rw [Int.mul_sub, Int.mul_sub, Int.mul_add, Int.sub_mul, Int.mul_assoc]
    rw [show (3 : Int) = 2 + 1 from rfl]
    simp only [Int.add_mul, Int.one_mul]
    omega
  have hneg : 2 * h - b < 0 := by omega
  have h2 : (2 * h - b) * eps < 0 := Int.mul_neg_of_neg_of_pos hneg heps
  rw [h1]
  omega

theorem inventory_conservation_step
    (init_net prev_net next_net arr dem cum_before : Int)
    (hprev : prev_net = init_net + cum_before)
    (hstep : next_net = prev_net + arr - dem) :
    next_net = init_net + (cum_before + (arr - dem)) := by
  omega

theorem fifo_fill_rate_bounds
    (total_dem ending_bo : Int)
    (_hdem : 0 <= total_dem)
    (hbo_nonneg : 0 <= ending_bo)
    (hbo_le : ending_bo <= total_dem) :
    0 <= total_dem - ending_bo /\ total_dem - ending_bo <= total_dem := by
  omega

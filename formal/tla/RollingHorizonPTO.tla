---- MODULE RollingHorizonPTO ----
EXTENDS Integers, Sequences

CONSTANTS Horizon, LeadTime, MaxCap, TotalBudget, UnitCost

ASSUME Horizon \in 1..4
ASSUME LeadTime \in 0..2
ASSUME MaxCap \in 1..3
ASSUME TotalBudget \in 0..10
ASSUME UnitCost \in 1..3

VARIABLES t, netInv, cumSpend, committedQ, failedWeeks, done

vars == <<t, netInv, cumSpend, committedQ, failedWeeks, done>>

Init ==
    /\ t = 0
    /\ netInv = 0
    /\ cumSpend = 0
    /\ committedQ = [w \in 0..(Horizon - 1) |-> 0]
    /\ failedWeeks = {}
    /\ done = FALSE

SolveSuccess(q, dem) ==
    /\ ~done
    /\ t < Horizon
    /\ q \in 0..MaxCap
    /\ dem \in 0..2
    /\ (t + LeadTime >= Horizon => q = 0)
    /\ cumSpend + q * UnitCost <= TotalBudget
    /\ committedQ' = [committedQ EXCEPT ![t] = q]
    /\ cumSpend' = cumSpend + q * UnitCost
    /\ netInv' = netInv + (IF t >= LeadTime THEN committedQ'[t - LeadTime] ELSE 0) - dem
    /\ failedWeeks' = failedWeeks
    /\ t' = t + 1
    /\ done' = (t + 1 = Horizon)

SolveFail(dem) ==
    /\ ~done
    /\ t < Horizon
    /\ dem \in 0..2
    /\ committedQ' = [committedQ EXCEPT ![t] = 0]
    /\ cumSpend' = cumSpend
    /\ netInv' = netInv + (IF t >= LeadTime THEN committedQ'[t - LeadTime] ELSE 0) - dem
    /\ failedWeeks' = failedWeeks \cup {t}
    /\ t' = t + 1
    /\ done' = (t + 1 = Horizon)

Next ==
    \/ \E q \in 0..MaxCap, dem \in 0..2 : SolveSuccess(q, dem)
    \/ \E dem \in 0..2 : SolveFail(dem)
    \/ (done /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ t \in 0..Horizon
    /\ cumSpend \in 0..TotalBudget
    /\ failedWeeks \subseteq 0..(Horizon - 1)
    /\ done \in BOOLEAN

BudgetNeverExceeded == cumSpend <= TotalBudget

FailedWeekCommitsZero == \A w \in failedWeeks : committedQ[w] = 0

LeadTimeCutoffRespected ==
    \A w \in 0..(Horizon - 1) : (w + LeadTime >= Horizon) => committedQ[w] = 0
====

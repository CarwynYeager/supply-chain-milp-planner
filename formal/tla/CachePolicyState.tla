---- MODULE CachePolicyState ----
EXTENDS Integers

CONSTANTS Hashes, WVals

ASSUME Hashes = {1, 2}
ASSUME WVals = {1200, 1800}

VARIABLES codeHash, diskHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch, cacheHit

vars == <<codeHash, diskHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch, cacheHit>>

CanUseDiskCache(ch, dh, ju, wm, bw, pa, pm) ==
    (ch = dh) /\ (~ju) /\ (wm = bw) /\ (~pa) /\ pm

Init ==
    /\ codeHash = 1
    /\ diskHash = 1
    /\ jsonUpload = FALSE
    /\ baseWMax = 1800
    /\ wMax = 1800
    /\ policyActive = FALSE
    /\ presetMatch = TRUE
    /\ cacheHit = CanUseDiskCache(codeHash, diskHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch)

ChangeCode ==
    /\ codeHash' \in Hashes
    /\ UNCHANGED <<diskHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch>>
    /\ cacheHit' = CanUseDiskCache(codeHash', diskHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch)

RebuildDiskCache ==
    /\ diskHash' = codeHash
    /\ UNCHANGED <<codeHash, jsonUpload, wMax, baseWMax, policyActive, presetMatch>>
    /\ cacheHit' = CanUseDiskCache(codeHash, diskHash', jsonUpload, wMax, baseWMax, policyActive, presetMatch)

ToggleInputs ==
    /\ jsonUpload' \in BOOLEAN
    /\ wMax' \in WVals
    /\ policyActive' \in BOOLEAN
    /\ presetMatch' = (wMax' = baseWMax)
    /\ UNCHANGED <<codeHash, diskHash, baseWMax>>
    /\ cacheHit' = CanUseDiskCache(codeHash, diskHash, jsonUpload', wMax', baseWMax, policyActive', presetMatch')

Next == ChangeCode \/ RebuildDiskCache \/ ToggleInputs

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ codeHash \in Hashes
    /\ diskHash \in Hashes
    /\ jsonUpload \in BOOLEAN
    /\ wMax \in WVals
    /\ baseWMax \in WVals
    /\ policyActive \in BOOLEAN
    /\ presetMatch \in BOOLEAN
    /\ cacheHit \in BOOLEAN

NoStaleOrMismatchedCacheHit ==
    cacheHit => (codeHash = diskHash /\ ~jsonUpload /\ wMax = baseWMax /\ ~policyActive /\ presetMatch)
====

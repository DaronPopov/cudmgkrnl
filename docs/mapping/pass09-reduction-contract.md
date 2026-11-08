# PASS 09 SumFloat contract

`mapping::SumFloatDescriptor` requests one collective operation:

```text
input: Runtime-owned buffer containing at least N float32 values
output: Runtime-owned buffer containing at least one float32 value
geometry: one-dimensional [0, N)
result: output[0] = sum(input[i]), for i in [0, N)
```

`N` must be positive. The output is overwritten; callers need not initialize it. Input and output may not alias. Invalid ownership, stale handles, insufficient extents, and invalid counts are rejected before command publication or buffer pinning. The operation is represented by its own descriptor because it is collective and is not an `IndependentContext` mapped operation.

The Runtime accepts finite and non-finite float inputs without scanning the buffer. IEEE NaN/infinity behavior and output overflow therefore follow the executed floating-point additions and float conversion. The implementation accumulates thread-local values in double, reduces within each CTA, then combines CTA partials in increasing CTA index order. The ordinary path uses one CTA; resident results can vary slightly with resident CTA count because the partition and addition tree change. Bitwise equality with a sequential float CPU sum is not promised.

Qualification compares against a long-double CPU reference after conversion to float, using `abs(actual-reference) <= 1e-6 + 2e-6*abs(reference)` for the documented bounded test data. The all-ones coverage probes use exact integer sums through the tested maximum, so their exact expected result also detects omitted or duplicated contributions.

Completion means all input contributions were consumed and the final scalar write preceded the Runtime's existing completed-ticket publication. The caller may read the result after submission completion under the existing Runtime transfer rules.

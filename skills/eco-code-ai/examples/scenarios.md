# Evaluation scenarios

These cases guide evaluation of the Skill. They are not measured claims. Tests that use synthetic counters are identified in code as synthetic.

1. **Energy decreases:** repeated direct package-counter samples are consistently lower, functional tests pass, and measured latency/RSS do not show a clear regression. Report the joule delta and counter scope as measured; do not attribute it to the process.
2. **Memory decreases:** sampled RSS falls across observed runs, duration does not clearly worsen, and energy is unavailable. Report a measured RAM signal and explicitly leave energy unavailable.
3. **Performance improves:** observed duration ranges are separated and functional validation passes, while energy counters are missing. Report time as measured and energy as unavailable.
4. **Metrics trade off:** RSS improves while package energy rises. Surface both values and request/review the defined budget; do not summarize this as an unqualified win.
5. **Quality regression:** a visually cheaper result reduces required fidelity or a functional test fails. Reject the candidate even if the performance metrics improve.
6. **No evidence:** source code is shorter but no relevant metric or workload was measured. Do not call this an optimization result.

See [tests/behavior-cases.md](../tests/behavior-cases.md) for the human-reviewed rubric and `tests/test_compare.py` for synthetic comparator cases.

# Contributing

1. **No number without a log.** A result needs its command, commit, sample count and interval. Scripts in `scripts/` write these into one JSON file per run.
2. **No assumed values in results.** Do not turn a guessed delay, slot size or deadline into a latency or accuracy figure.
3. **Say what was simulated**, and what was not.
4. **Link changes** must pass `sionna_bridge/tests/test_link.py` on real Sionna. Do not add a fallback model.
5. **Withdrawn claims** go into [CORRECTIONS.md](CORRECTIONS.md), not out of sight.
6. Changing anything in `link.py` that affects error rates means rerunning `scripts/calibrate_mcs.py`.

Before a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
pytest sionna_bridge/tests
```

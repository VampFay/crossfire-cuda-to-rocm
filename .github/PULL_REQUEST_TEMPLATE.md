## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New Wave64 audit rule / analyzer improvement
- [ ] LLM provider / agent repair improvement
- [ ] Sandbox / security hardening
- [ ] Documentation / CI

## Checklist

- [ ] `ruff check .` exits 0 with 0 errors
- [ ] `PYTHONPATH=backend FIREWORKS_API_KEY=test ALLOW_STUB_FALLBACK=true ALLOW_STUB_SANDBOX=true pytest backend/tests/ -v` passes 100% with 0 warnings
- [ ] Added or updated unit tests covering the changes
- [ ] Verified no unintended edits outside the intended scope

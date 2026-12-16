---
name: fix-failing-test
description: Fix a failing test by fixing the code under test, not by weakening the assertion.
---
Fixing a failing test:
1. Read the failure output first: name the exact assertion, expected value, and actual value before editing anything.
2. Decide which side is wrong. The test is the specification unless the task says the behaviour changed; fix the code, not the assertion.
3. Find the smallest code change that makes the actual value correct for the stated reason — check boundary cases the test names (empty, zero, one, maximum) explicitly.
4. Never delete, ignore, or loosen the test to make it pass, and never special-case the test's literal input values in production code.
5. Re-run the single failing test, then the surrounding test module, before declaring done.
If the failure is a compile error, fix the first error only and re-check; later errors are usually consequences.

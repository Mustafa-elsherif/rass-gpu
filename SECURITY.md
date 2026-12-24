# Security

Please report a vulnerability privately through [GitHub's advisory form](https://github.com/Mustafa-elsherif/rass-gpu/security/advisories/new).

- **Inputs.** Trace files are pinned by SHA-256 and refused if they differ; only https is read. The simulator validates every number it reads and exits on anything out of range. It is built with warnings as errors and tested under AddressSanitizer and UndefinedBehaviorSanitizer.
- **No shell.** Python starts the simulator with an argument list, never through a shell, and with a time limit.
- **The page.** A strict content security policy, no third-party requests, no storage.
- **The pipeline.** Actions pinned to full commits, no persisted checkout token, CodeQL for Python, JavaScript and C, weekly Dependabot updates.

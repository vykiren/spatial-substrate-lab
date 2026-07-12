# Privacy and Household Information

This public repository must not contain information that identifies a contributor's household, workstation, or local network.

## Do not commit

- personal names or email addresses unless intentionally used for public attribution;
- operating-system usernames, hostnames, device names, or home-directory paths;
- absolute drive layouts or local mount points;
- public or private IP addresses, MAC addresses, router names, or network topology;
- serial numbers, machine UUIDs, account identifiers, or local service URLs;
- exact household hardware inventory when it is not scientifically necessary;
- screenshots containing desktop notifications, account names, browser profiles, or nearby-device information;
- raw logs or metadata that expose local process IDs, paths, timestamps, or environment variables;
- prompts, datasets, or artifacts containing personal or proprietary information.

## Public attribution

Names, ORCIDs, and public profile links belong only in explicit attribution files such as `CITATION.cff`, and only with the person's approval. Commit email addresses should use a public or platform-provided noreply address when privacy is preferred.

## Result publication

Publish aggregate statistics and sanitized summaries. Keep raw model caches, captures, trajectories, machine logs, and runtime diagnostics outside Git. Remove local paths and execution timestamps from copied result summaries.

## Automated check

Run:

```bash
python scripts/privacy_scan.py
```

The scan rejects common home paths, drive-root paths, emails, IP/MAC addresses, UUIDs, credential formats, known local environment fingerprints, and hardware identifiers. It is a defense-in-depth check, not a substitute for human review.

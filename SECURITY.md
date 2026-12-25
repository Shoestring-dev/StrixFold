# Security

## Reporting a problem

Please do not describe a security problem in public. If this repository's
[Security tab](https://github.com/Shoestring-dev/StrixFold/security) shows **Report a vulnerability**, use it: only you and
the maintainers can read what you send there. If it doesn't, open an issue that says only that you have found one, with no
details, and we will agree on a private way to send them.

Tell us the commit, what someone could do with the problem, and the steps to see it. Leave out real keys, passwords and
private prompts. If a key of yours has been exposed, change it first and report afterwards.

There are no release branches. Fixes go to `main`, so please check that the problem is still there on the latest commit.

## What the server protects, and what it does not

- **By default only the box itself can reach the API.** `SERVE_HOST` is `127.0.0.1` in `tools/dsv41-hip/serve.conf`, and
  no key is asked for.
- **Set a key before you open it to a network.** With `SERVE_HOST=0.0.0.0` and no key, anyone who can reach the port can
  use the model and read the metrics. Put a key in a file on the box that runs rank 0 (node0 in the guides), and name
  the file in `API_KEY_FILE`. If you work on node1, make the file on node0 (`ssh node0`), not where you are:

  ```bash
  (umask 077; echo "mykey: $(openssl rand -hex 32)" > ~/strixfold-keys)
  ```

  ```bash
  API_KEY_FILE='$HOME/strixfold-keys'
  ```

  Clients send the part after `mykey:`. [docs/api.md](docs/api.md) has the file's format and how to change keys without a
  restart. `/health` stays open.
- **The API is plain HTTP.** The key and every prompt cross the network unencrypted. Outside a network you trust, use a
  VPN or a reverse proxy with TLS.
- **The link between the two boxes has no password and no encryption.** Rank 0 listens on `MASTER_IP` and takes the first
  connection it gets. Keep that address on the direct cable or on a network of its own.
- **Prompts can stay on disk.** The disk tier (`PROMPT_DISK_GIB`) keeps prompt states, in a directory only your user can
  open. The probe, chat and bench replies are kept in each run's directory under `RUN_ROOT`.
- **Settings files are code.** `serve.conf` is a shell file that the scripts run. Read one that somebody sends you before
  you use it.

## Keys in issues and logs

Do not paste keys, tokens or passwords in issues, pull requests or the Discord. The server logs a key's label, never the
key, and `API_KEY_FILE` keeps it out of the command line and `resolved-rank0.json`. Look through a log before you post it
all the same. An edit does not take back what was posted, so change any key that got out.

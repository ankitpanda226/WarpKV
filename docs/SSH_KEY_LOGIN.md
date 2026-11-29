# User-operated SSH key login

The user selected key authentication for convenience while keeping the local
code → user-run upload/Slurm submission → download → local analysis workflow.
The project SSH configuration references ~/.ssh/id_ed25519_cook, restricts key
offers to that identity, and enables agent/keychain support on macOS. The Apple
UseKeychain option is ignored by other SSH clients that do not support it.

No key file or agent was created/changed by this configuration update. The prior
key files were absent when checked. Create a passphrase-protected key and upload
only its public half from your own Mac Terminal:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_cook -C "COOK GPU projects"
cat ~/.ssh/id_ed25519_cook.pub | ssh -l 'ankitpanda@umass.edu' cook.cs.umass.edu 'umask 077; mkdir -p ~/.ssh; chmod 700 ~/.ssh; cat >> ~/.ssh/authorized_keys; chmod 600 ~/.ssh/authorized_keys'
/usr/bin/ssh-add --apple-use-keychain ~/.ssh/id_ed25519_cook
ssh -F config/ssh_config -o BatchMode=yes cook-gpu 'echo SSH_OK'
```

Run each command individually from this repository directory. Choose a new key
passphrase at the ssh-keygen prompt; enter the university password only at the
remote installation prompt. Do not overwrite an existing key or share private
key contents/passphrases. The .pub file is the public half uploaded to COOK.
An initial host-key prompt should be checked using official host information.

If the final command prints SSH_OK, the same project SSH configuration will be
used by scripts/cook.sh for rsync, submission and fetch. Password fallback is
still possible if key authentication fails. Key/agent caching can expire;
AddKeysToAgent/UseKeychain help unlock this specific key on macOS.

This does not enable post-quantum key exchange or suppress warnings. A read-only
preauthentication check observed OpenSSH_9.9 on COOK offering only classical
KEX algorithms and selecting curve25519-sha256. The local client already offers
hybrid post-quantum algorithms; server-side configuration/support needs CSCF
attention. No server configuration or encryption algorithms were changed.

Reference: https://www.openssh.org/pq.html

## User verification

On November 29, 2026 the user created the passphrase-protected dedicated key,
installed its public half, added it to the macOS agent, and ran the project
configuration test. Terminal output printed SSH_OK with BatchMode enabled.
Key authentication is therefore verified in the user's Terminal. The assistant
has not used the key for authenticated remote commands. The post-quantum
warning remains visible, unchanged and separate from this authentication result.

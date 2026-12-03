# Troubleshooting

pyopr checks the project file, the connection and the disk before it downloads or processes anything, and stops with a one-line message when something is wrong. Gateway problems have their own table below; see also **[Install](Install.md)**.

When a step fails, its row turns red with the reason underneath. For example, a raw file your CReSIS account cannot read:

![pyopr stopped at the raw-file list: a 2018 raw file on board 1 is not readable for this account](../screens/failure.svg)

| You see | It means | Do this |
| --- | --- | --- |
| `pyopr: command not found`, or `No module named 'pyopr'` | the pyopr environment is not switched on in this terminal | `source ~/miniforge3/bin/activate && conda activate pyopr` (see **[Install](Install.md)**) |
| `unknown segment ...` or `frame N not in segment ... (frames 1-M)` | a typo in `[flights]`, or the frame number is past the segment's end | check the name against CReSIS's flight list; the message gives the segment's frame range |
| `no open connection to cresis-gw` | you have not logged in this session, or the connection has closed | `ssh cresis-gw`, log in, `exit`, run again |
| `raw file ... is not readable for you on the server` | your CReSIS account has no access to that season's raw data | ask CReSIS for access to the season; nothing has been downloaded yet |
| `not enough disk: needs about X GB, Y GB free` | the plan needs more space than the work folder has | free space, use a bigger disk, or process fewer frames at a time |
| `output inside a source folder` | `work_folder` points inside CReSIS's data folders | choose a folder of your own |
| A message about phase-preserving methods and `line_rng` | averaging was requested for `standardphase` | add `"array.line_rng" = 0` and `"array.dline" = 1` under `[changes]` |
| A message naming an OPR file and saying a step or option is not ported | pyopr does not do that yet; it stopped before writing anything | use a supported step or option, or ask the developers |
| The run stopped partway (connection lost, job time limit) | nothing is wrong with the files done so far | run the same command again; it skips files already downloaded and remakes the products |
| Anything else: a Python traceback, a crash, images that look wrong | a possible bug | report it, as below |

## Installs, downloads and long runs

| You see | It means | Do this |
| --- | --- | --- |
| `Note:` pyopr is not running from your own environment | a shared or other Python comes first on your search path | `which pyopr` should point into your environment; if not, put it first (see **[Install](Install.md)**, step 4) and reinstall |
| `CERTIFICATE_VERIFY_FAILED` when downloading the parameter sheet | the Python in use cannot find trusted certificates (common with a shared Anaconda) | run from your own environment; or set `SSL_CERT_FILE` to the system's bundle, e.g. `/etc/pki/tls/certs/ca-bundle.crt` |
| `copy into ... failed (rsync exit N)` | a file could not be copied from CReSIS | the full rsync message is in `logs/rsync_error_<time>.log` in the work folder; send it with your report |
| A long run stopped with no error, its log ends mid-step | on servers whose disks need a login ticket (Kerberos, e.g. network storage), the ticket ran out during the run | renew the ticket before long runs (`kinit`, or `kinit -R` while it is still valid), then run the same command again |

## CReSIS gateway

| You see | It means | Do this |
| --- | --- | --- |
| `Connection closed by ... port 443`, no password prompt | the gateway is refusing this computer, usually for a while after many connections in a short time | **do not retry**; wait (often a few hours) or ask CReSIS IT. Retrying can extend the block. Logging in from another computer tells a blocked computer from a gateway problem |
| `Could not resolve hostname cresis-gw` | this computer has no `cresis-gw` entry | add it on **this** computer, the one running pyopr (Install, step 5) |
| `no argument after keyword "user"` | the `User` line in `~/.ssh/config` is empty | fill in your CReSIS user name |
| `Permission denied` | wrong password, or Duo not approved | log in again by hand; check your CReSIS account |

## Reporting a problem

Open an issue in the pyopr repository, or write to the developers, with:

1. the project file and the command you ran;
2. the run record from `runs/` and the last 30 lines of the log from `logs/`;
3. `pyopr run --version` and `python --version`.

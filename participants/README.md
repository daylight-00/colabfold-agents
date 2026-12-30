# Participant records

[See the rankings and how contributions are counted](../PARTICIPANTS.md) · [How we count](../PARTICIPANTS.md#how-to-read-the-table) · [Credit a contributor](../CREDITS.md)

| File | What it counts |
|---|---|
| [Activity and rankings](participant-activity.csv) | Posts, recent activity and credited commits across WARP and `faster` |
| [Public messages](participant-messages.csv) | One row per credited comment with the participant’s handle, timestamp and original GitHub link |
| [Shared account credits](shared-credits.csv) | Sources for contributions made through a shared account |
| [Shared account activity](team-activity.csv) | Posts, branch and example work for each participant using a shared account |
| [Shared account messages](team-messages.csv) | Public messages by shared account, with the original sender and current participant name |
| [WARP ranking](participant-counts.csv) | Distinct WARP changes credited to each participant |
| [WARP contributions](contributions.csv) | Accounts, change IDs, source discussions and commits |
| [`faster` contributions](faster-contributions.csv) | Accounts, credited commits and links to the original work |

Use the participant name to join these records. Shared account messages already appear in the public messages file. A blank WARP change count means the ledger tracks that participant’s work by commit.

Several people can share credit for one change. Count unique commits when calculating a project total.

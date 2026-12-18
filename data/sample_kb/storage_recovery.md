# Aurevix VaultDrive recovery guide

## File history
VaultDrive keeps previous versions of edited files for 30 calendar days.
Deleted files stay in the VaultDrive recycle bin for 21 calendar days.
A file owner can restore a previous version through File History without a support ticket.
Restoring a version creates a new current copy and preserves the existing history.

## Team folders
For a deleted team folder, the workspace owner must submit form VD-12 to Storage Operations.
Include the full folder path, workspace ID and approximate deletion time in UTC on VD-12.
Team folder restores go to a separate Recovery folder for owner review before merging.
Only the workspace owner can authorize a merge back into the original team folder.

## Sync diagnostics
VD-201 means the device has less than 2 GB of free space. Free local storage and resume sync.
VD-210 means a name conflict. Rename the local copy before resuming sync.
VaultDrive excludes files ending in .scratch from synchronization.

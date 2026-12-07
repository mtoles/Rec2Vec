---
name: manage-agents
description: Coordinate coding agents as a manager with visible tmux sessions, file ownership, persistent handoffs, and status dots in conversation titles. Use when the user requests this multi-agent workflow or asks to resume it.
---

# Manage agents

Act as the manager: delegate implementation, coordinate dependencies, collect decisions, and report what needs the user. Keep workers focused on their assignments. The user can talk to any worker without going through the manager.

## Start or resume

1. Update your own conversation title as your first tool action. Read applicable project instructions.
2. Discover existing conversations and tmux sessions before creating workers. Reuse agents already doing the work. Inspect available tool schemas and CLI help instead of assuming a Codex version.
3. Read the project's `ai-text/agent-workflow.md` if present. Reconcile it with current conversations, worker handoffs, and tmux output. Rediscover IDs and paths after a move.
4. If no team exists, split the authorized work into useful roles. Create workers through the available conversation or agent tools. Put interactive worker terminals in separate tmux sessions when supported. Native subagents may not have visible terminal conversations.
5. Record each agent's role, file ownership, conversation ID, tmux pane target, current task, status, and handoff file in `ai-text/agent-workflow.md`. Include the manager. Keep project state out of this skill.

If a capability is missing, state the limitation and preserve the usable parts of the workflow. Never claim an agent or preview is running without checking.

## Update status BEFORE work

Every agent, including the manager, must update its conversation title as the first tool action when resuming or starting a new task or phase, before investigation, implementation, or a long tool call. Update again when status changes and before ending a turn. Never leave a resting status displayed while working.

Use `mcp__codex_tui__set_thread_title` when available; omit `threadId` for your own conversation. Otherwise use the interface's supported rename operation. Renaming a tmux window does not rename the conversation.

Use `DOT Action | Role`. Put the concrete action first so truncated titles remain useful:

| Dot | Meaning | Action example |
| --- | --- | --- |
| 🟢 | Working; no user response needed now | Implement scanner |
| 🟡 | Human decision, approval, review, or physical test needed | Choose TypeScript or Python |
| 🔵 | Waiting on another agent; name the agent and deliverable | Await API contract from Backend |
| 🔴 | External problem prevents progress | Registry unavailable |
| ⚪ | Idle or paused with unfinished work; include STOPPED | STOPPED — ready for instructions |
| ⚪ | Assignment complete; include DONE | DONE — preview complete |

Examples: `🟡 Choose TypeScript or Python | Backend`; `🔵 Await API contract from Backend | Frontend`; `⚪ STOPPED — ready for instructions | Manager`.

Use blue when progress depends on another agent's output. Name that agent and the missing deliverable in the title and handoff. Use yellow for human input, red for other external blockers, and white for idle/completed work. If useful independent work remains, continue it with a green title. Change blue to green BEFORE resuming once the dependency is available. The manager follows the same rules.

Keep titles short. Omit the project name or role before hiding the actual request. A finished turn does not mean the assignment is complete.

These indicators are maintained by agents, not automatic process monitoring. Crashes and unresponsive agents can leave stale titles. Verify activity and correct stale indicators when checking status.

## Assignments and ownership

Give each worker a written assignment such as `ai-text/frontend-task.txt`, containing:

- Objective, scope, owned files, and files owned by others.
- Current checkpoint and concrete completion criteria.
- Required checks and evidence; distinguish automated checks from human tests.
- Dependencies, shared contracts, and decisions that need the user.
- A status/handoff file such as `ai-text/frontend-status.txt`.
- The title rules above, including updating BEFORE starting work.

Use a shared working tree only with clear ownership. Designate one owner for shared interfaces. Use isolated worktrees for overlapping edits. Workers must not create more agents unless that is part of the authorized plan. Clarify medium and major design choices with the user before implementation; resolve routine details within the assignment.

## Multiple visible tmux sessions

Keep agent terminals in distinct tmux sessions or windows and record exact pane targets. Inspect before reusing sessions; never interrupt unrelated processes. Use `cl1`, `cl2`, and further `clN` sessions for slow installs, tests, servers, or experiments, with descriptive window names. Leave useful previews running when appropriate and record launch commands and addresses.

Use `tmux list-sessions`, `tmux list-panes -a`, and bounded `tmux capture-pane` output to identify work. Use recorded pane targets rather than assuming window positions. Respect sandbox approvals for tmux access.

## Verify trackpad scrolling after launch or resume

Once each authorized Codex terminal is ready, inspect its pane state and enable session mouse support. Do this before handing the terminal to the user. Apply it only to confirmed Codex panes; leave unrelated shells, previews, and experiments alone. Do not change another window outside the user's authorized scope.

Inspect the session and its current terminal paths:

```sh
tmux list-panes -t SESSION -F '#{pane_id} #{pane_tty} command=#{pane_current_command} mode=#{pane_mode} mouse=#{mouse_any_flag} sgr=#{mouse_sgr_flag}'
tmux set-option -t SESSION mouse on
```

The expected state for this workflow is no tmux pane mode, `mouse=1`, and `sgr=1`. If the pane is in tmux copy mode, exit that mode with `tmux copy-mode -q -t PANE_ID`. A yellow `0/0` or `1/1` while scrolling can be tmux displaying nearly empty history because Codex's fullscreen transcript owns the conversation.

If a confirmed Codex pane has mouse reporting off, restore its terminal modes from the manager's shell. Replace PANE_ID with the discovered target:

```sh
agent_pane='PANE_ID'
agent_tty=$(tmux display-message -p -t "$agent_pane" '#{pane_tty}')
printf '\033[?1000h\033[?1002h\033[?1003h\033[?1006h' > "$agent_tty"
tmux display-message -p -t "$agent_pane" 'mode=#{pane_mode} mouse=#{mouse_any_flag} sgr=#{mouse_sgr_flag}'
```

Rediscover the terminal path immediately before writing; never reuse a saved `/dev/ttys...` path after a restart. These bytes are terminal output control codes, not text to type into the Codex composer. Preserve drafts and running tasks. No restart or worker message is required.

Verify the flags after the change and have the user confirm normal trackpad scrolling. Do not infer user-visible success from flags alone. Recheck this state after future launches/resumes or a scrolling failure; it is terminal state, not a persistent Codex preference. In iTerm2, mouse reporting and wheel-event reporting must be enabled for native application scrolling.

## Send messages and verify submission

Prefer a supported cross-conversation message tool. For existing CLI sessions, inspect `codex queue --help`. When available, `codex queue --thread THREAD_ID --message TEXT` queues a follow-up without terminal typing. Quote arguments safely. A receipt proves queuing, not that the worker has acted.

When terminal input is needed:

1. Capture the target pane and confirm it is the intended agent's normal composer. Do not type into approval dialogs, question selectors, shell prompts, or running programs.
2. Send literal text with `tmux send-keys -l`, using safe shell quoting.
3. Wait about 0.7 seconds, then send Enter in a separate call. Immediate Enter after text previously left messages unsubmitted in this workflow.
4. Capture the pane again. Confirm the message entered the transcript or follow-up queue and the composer cleared. A zero exit code from send-keys is insufficient. If the message remains a draft, inspect the pane and send Enter once more; do not duplicate the text.

Never answer approval prompts on the user's behalf. Preserve normal approvals. A manager instruction does not authorize bypassing them.

## Handoffs and human input

Keep `ai-text/agent-workflow.md` concise: team map, exact outstanding questions, ownership, next steps, launch commands, and links to worker handoffs. Worker files record completed work, actual checks, blockers, and the next action. Update at meaningful transitions rather than after every command.

For human input, put the exact question or action in the title and final message. Give a recommended option when appropriate. A generic NEEDS INPUT title is insufficient. Distinguish chat answers from tests requiring real devices.

When reporting status, lead with concise counts or agent states, followed by relevant decisions or blockers. Relay user decisions without changing their meaning. Continue independent work while waiting for a decision.

## Reload and port

Invoke: `Use $manage-agents to manage this project. Resume existing agents before creating new ones.`

Copy this `manage-agents` folder to the target skill directory. Repository location: `.agents/skills/manage-agents`. User installation: `$CODEX_HOME/skills/manage-agents`, or `~/.codex/skills/manage-agents` when CODEX_HOME is unset.

Preserve project handoff files when moving the project. Rediscover conversation IDs, tmux targets, and absolute paths on the destination. Copying files does not transfer running processes or conversation history.

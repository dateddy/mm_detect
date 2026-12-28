---
name: attack
description: Tries to break finished work before somebody else does, then repairs it. A suspected hole is reproduced, kept as a failing test, fixed at its cause, and the attack goes on until a round finds nothing. Use before reporting a task as done when it touches input from outside, permissions, money, stored data, concurrency or a check that others rely on, and when the user types /attack or asks to find weaknesses, harden or stress-test something.
argument-hint: [file, feature or branch; without it the changes of this branch]
---

# Attack your own work

The tests that came with the work show that it does what its author had in mind. This looks for what they did not have in mind.

## 1. Write down the promises
From the plan's Contract, the docs, the messages and the callers: what must always hold, and what must never happen. Five to ten lines. A promise nobody can break is not worth a line; a check that can be switched off without anyone noticing is worth the first one.

## 2. Try to break them
| Angle | Try |
|---|---|
| Input | empty, huge, wrong type, line breaks inside a value, other alphabets, quotes, a path spelled another way (`./a`, `a\b`, other case, a link, `..`) |
| State | run it twice, stop it half-way, a file left over from yesterday, two at once, the order reversed |
| Surroundings | another system, another setting of the user, a tool that is missing or old, no network, a full disk |
| The checks themselves | can one pass without having looked at anything? be avoided by committing, renaming, moving, an alias, a variable? does a crash count as a yes? |
| Neighbours | callers that were not updated, a second place that does the same thing and still has the old behaviour |

Put the attempts into one script in a temporary directory, with throwaway data and repositories. One line per attempt, `HOLE` or `ok`, all of it in about a minute. Attack copies only: no live system, no real data, nobody else's service.

## 3. Keep what is real
What does not reproduce is not a finding. For each hole that does:
1. Add it to the project's own tests and see it fail for the reason you expect.
2. Fix the cause, not the one input. Look for the same cause elsewhere.
3. See the test pass, and add the ordinary use next to it, so that the fix does not refuse what is legitimate.

Then attack again, the fixes first: they are the newest and least tested code. Stop when a round finds nothing new, or after three rounds.

## 4. Report
How many attempts, how many holes, what each one allowed, the name of its test, and what you did not try. An existing test whose expected value you had to change is named with the reason; that needs the user's OK.

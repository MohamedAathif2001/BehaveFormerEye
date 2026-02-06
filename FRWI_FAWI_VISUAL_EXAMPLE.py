"""
Visual Example: FRWI/FAWI Calculation Difference

WRONG APPROACH (mixing all users):
=====================================
Timeline (all users mixed):
[User1-genuine] [User1-impostor] [User1-impostor] [User2-genuine] [User2-impostor] ...
      ✓               ✗                ✗               ✓               ✗

Problem: No temporal continuity! Jumps between different users' sessions.
FRWI calculation: ❌ Meaningless (tracks rejection across different users)


CORRECT APPROACH (per user, then average):
===========================================

User 1's Timeline (continuous session):
[genuine1] [genuine2] [genuine3] [impostor1] [impostor2] [impostor3] ...
    ✗         ✗          ✓           ✗           ✗           ✗
    
FRWI for User1 = max time genuine rejected = time(genuine1 + genuine2)
FAWI for User1 = max time impostor accepted = 0 (all rejected)

User 2's Timeline (continuous session):
[genuine1] [genuine2] [genuine3] [impostor1] [impostor2] [impostor3] ...
    ✓         ✓          ✓           ✓           ✓           ✗
    
FRWI for User2 = 0 (never rejected)
FAWI for User2 = time(impostor1 + impostor2)

Final FRWI = average(FRWI_user1, FRWI_user2, ...)
Final FAWI = average(FAWI_user1, FAWI_user2, ...)


REAL-WORD INTERPRETATION:
==========================

FRWI (False Rejection Within Interval):
"When a genuine user logs in and is using the system continuously,
 what's the maximum time they have to wait before the system accepts them?"

FAWI (False Acceptance Within Interval):
"When an impostor gains access and is using the system continuously,
 what's the maximum time they can stay logged in before being detected?"

These are continuous authentication metrics - they MUST track temporal sequences
for individual users/sessions, not mix different users together!
"""

CLINICAL PREDICTION UI ENHANCED FINAL

Run:
pip install -r requirements.txt
python app.py

Added UI-only enhancements:
1. Complete animated hospital icon on welcome page.
2. Theme selector: Dark Hospital, Light Medical, Colorful Sunset, Green Care.
3. Extra navigation step pills.
4. Personalized voice-over using patient name after login.
5. More complete Tamil/English/Hindi translations across pages.
6. Separate Graph Analysis window/page.
7. Existing ML, appointment, email confirmation, database, and PDF implementation kept unchanged.


UPDATE ADDED:
- Same email can now be registered with different patient names.
- Login now uses Patient Name + Email + Password.
- Same name with same email is blocked to avoid duplicate identical accounts.
- Existing database is migrated automatically to remove the old UNIQUE email rule.

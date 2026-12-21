import sqlite3
import hashlib
import secrets
import hmac
from pathlib import Path

db_file = Path(__file__).resolve().parent / "accounts.db"
rounds = 600_000


def init_db():
    with sqlite3.connect(db_file) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY COLLATE NOCASE,
                    email TEXT NOT NULL,
                    password TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    age INTEGER,
                    gender TEXT)""")


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(),
                               bytes.fromhex(salt), rounds).hex()


def register(username, email, password):
    username, email = username.strip(), email.strip()
    if len(username) < 3 or len(username) > 50:
        return False, "Use a username with 3 to 50 characters."
    if "@" not in email or "." not in email.split("@")[-1]:
        return False, "Enter a valid email address."
    if len(password) < 8:
        return False, "Password needs at least 8 characters."
    salt = secrets.token_hex(16)
    try:
        with sqlite3.connect(db_file) as con:
            con.execute("INSERT INTO users(username,email,password,salt) VALUES(?,?,?,?)",
                        (username, email, password_hash(password, salt), salt))
        return True, "Account created. You can log in now."
    except sqlite3.IntegrityError:
        return False, "That username already exists."


def login(username, password):
    with sqlite3.connect(db_file) as con:
        row = con.execute("SELECT username,password,salt FROM users WHERE username=?",
                          (username.strip(),)).fetchone()
    if row and hmac.compare_digest(row[1], password_hash(password, row[2])):
        return row[0]
    return None


def profile(username):
    with sqlite3.connect(db_file) as con:
        return con.execute("SELECT email,age,gender FROM users WHERE username=?",
                           (username,)).fetchone()


def update_profile(username, age, gender):
    with sqlite3.connect(db_file) as con:
        con.execute("UPDATE users SET age=?,gender=? WHERE username=?", (age or None, gender, username))


from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, send_file
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import json
from io import BytesIO
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = Flask(__name__)
app.secret_key = "clinical_prediction_secret_key"

DATASET_FILE = "health_symptom_dataset_5200.csv"
DB_FILE = "healthcare.db"



# ---------------- DATABASE ----------------
def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT NOT NULL,
        password TEXT NOT NULL
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS doctors(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        hospital TEXT NOT NULL,
        specialization TEXT NOT NULL,
        avatar TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        patient_name TEXT,
        age INTEGER,
        symptoms TEXT,
        disease TEXT,
        best_model TEXT,
        accuracy REAL,
        confidence REAL,
        confidence_json TEXT,
        reason TEXT,
        recommendation TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS appointments(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER,
        patient_name TEXT,
        patient_age INTEGER,
        prediction_id INTEGER,
        disease TEXT,
        hospital TEXT,
        doctor_id INTEGER,
        doctor_name TEXT,
        specialization TEXT,
        date TEXT,
        time TEXT,
        status TEXT DEFAULT 'Booked',
        email_status TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    columns = [row["name"] for row in c.execute("PRAGMA table_info(appointments)").fetchall()]
    if "email_status" not in columns:
        c.execute("ALTER TABLE appointments ADD COLUMN email_status TEXT")

    doctor_count = c.execute("SELECT COUNT(*) AS total FROM doctors").fetchone()["total"]

    if doctor_count == 0:
        doctors = [
            ("Dr Priya Sharma", "Apollo Hospital", "General Physician", "👩‍⚕️"),
            ("Dr Arjun Kumar", "Apollo Hospital", "Cardiologist", "👨‍⚕️"),
            ("Dr Meena Raj", "Global Hospital", "Dermatologist", "👩‍⚕️"),
            ("Dr Raj Menon", "Global Hospital", "Internal Medicine", "👨‍⚕️"),
            ("Dr Kavya Nair", "City Care Hospital", "Neurologist", "👩‍⚕️"),
            ("Dr Sanjay Bose", "City Care Hospital", "Pediatrician", "👨‍⚕️"),
            ("Dr Anita Joseph", "MedLife Hospital", "ENT Specialist", "👩‍⚕️"),
            ("Dr Vikram Rao", "MedLife Hospital", "Orthopedic", "👨‍⚕️"),
        ]

        for name, hospital, specialization, avatar in doctors:
            c.execute("""
            INSERT INTO doctors(name,hospital,specialization,avatar)
            VALUES(?,?,?,?)
            """, (name, hospital, specialization, avatar))

    conn.commit()
    conn.close()


init_db()



# Migration: allow same email with different patient names
def migrate_patients_allow_duplicate_email():
    conn = get_db()
    c = conn.cursor()

    table_info = c.execute("""
        SELECT sql FROM sqlite_master
        WHERE type='table' AND name='patients'
    """).fetchone()

    if table_info and table_info["sql"] and "UNIQUE" in table_info["sql"].upper():
        c.execute("ALTER TABLE patients RENAME TO patients_old")

        c.execute("""
        CREATE TABLE patients(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            password TEXT NOT NULL
        )
        """)

        c.execute("""
        INSERT INTO patients(id, name, email, password)
        SELECT id, name, email, password FROM patients_old
        """)

        c.execute("DROP TABLE patients_old")
        conn.commit()

    conn.close()


migrate_patients_allow_duplicate_email()


# ---------------- MACHINE LEARNING ----------------
def load_dataset():
    if not os.path.exists(DATASET_FILE):
        raise FileNotFoundError(
            "health_symptom_dataset_5200.csv not found. Keep it in the same folder as app.py"
        )

    df = pd.read_csv(DATASET_FILE)
    df.columns = [str(c).strip() for c in df.columns]

    target_col = None
    for col in ["disease", "Disease", "prognosis", "Prognosis", "target", "Target"]:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        target_col = df.columns[-1]

    symptom_cols = [c for c in df.columns if c != target_col]
    return df, symptom_cols, target_col


df, symptom_columns, target_col = load_dataset()

X = df[symptom_columns].copy()
y = df[target_col].copy()

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y if y.nunique() > 1 else None
)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=2000)
}

model_scores = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    model_scores[name] = round(accuracy_score(y_test, pred) * 100, 2)

best_model_name = max(model_scores, key=model_scores.get)
best_model = models[best_model_name]
best_accuracy = model_scores[best_model_name]


def get_confidence(input_row):
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba([input_row])[0]
        classes = list(best_model.classes_)
        pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)[:5]
        top_conf = round(float(pairs[0][1]) * 100, 2)
        conf_json = [
            {"disease": str(cls), "confidence": round(float(prob) * 100, 2)}
            for cls, prob in pairs
        ]
        return top_conf, conf_json

    return best_accuracy, [{"disease": "Predicted Disease", "confidence": best_accuracy}]


def disease_recommendation(disease):
    d = str(disease).lower()

    if "flu" in d:
        return "Take rest, drink warm fluids, avoid cold food, and consult a doctor if fever continues."
    if "cold" in d:
        return "Stay hydrated, take steam inhalation, rest well, and avoid dust exposure."
    if "diabetes" in d:
        return "Maintain a balanced diet, exercise regularly, monitor sugar levels, and consult a diabetologist."
    if "malaria" in d:
        return "Consult a doctor immediately, avoid mosquito bites, use nets, and complete prescribed medicines."
    if "dengue" in d:
        return "Drink more fluids, monitor platelet count, avoid self-medication, and visit hospital if symptoms worsen."
    if "allergy" in d:
        return "Avoid allergens, keep surroundings clean, and consult a specialist if breathing difficulty occurs."
    if "covid" in d:
        return "Wear a mask, isolate, drink fluids, monitor oxygen level, and consult a doctor."

    return "Eat healthy food, drink enough water, take proper rest, and consult a doctor for confirmation."


def disease_reason(disease, symptoms, model_name, accuracy, confidence):
    selected = ", ".join(symptoms)
    return (
        f"The disease {disease} was detected because the selected symptoms ({selected}) matched the trained "
        f"symptom patterns in the dataset. {model_name} was selected because it achieved the highest testing "
        f"accuracy of {accuracy}%. The prediction confidence for this patient input is {confidence}%."
    )


def get_hospital_data():
    conn = get_db()
    rows = conn.execute("""
        SELECT id,name,hospital,specialization,avatar
        FROM doctors
        ORDER BY hospital,name
    """).fetchall()
    conn.close()

    doctors = [dict(r) for r in rows]
    hospitals = sorted(list(set(d["hospital"] for d in doctors)))
    return hospitals, doctors


# ---------------- ROUTES ----------------
@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/patient_register", methods=["GET", "POST"])
def patient_register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_db()

        existing_patient = conn.execute(
            "SELECT * FROM patients WHERE LOWER(email)=LOWER(?) AND LOWER(name)=LOWER(?)",
            (email, name)
        ).fetchone()

        if existing_patient:
            conn.close()
            flash("This same patient name is already registered with this email. Please login.", "error")
            return redirect(url_for("patient_login"))

        conn.execute(
            "INSERT INTO patients(name,email,password) VALUES(?,?,?)",
            (name, email, generate_password_hash(password))
        )
        conn.commit()
        conn.close()

        flash("Patient registered successfully. Please login.", "success")
        return redirect(url_for("patient_login"))

    return render_template("patient_register.html")


@app.route("/patient_login", methods=["GET", "POST"])
def patient_login():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_db()
        patient = conn.execute(
            "SELECT * FROM patients WHERE LOWER(email)=LOWER(?) AND LOWER(name)=LOWER(?)",
            (email, name)
        ).fetchone()
        conn.close()

        if patient and check_password_hash(patient["password"], password):
            session.clear()
            session["patient_id"] = patient["id"]
            session["patient_name"] = patient["name"]
            session["patient_email"] = patient["email"]
            flash("Patient login successful.", "success")
            return redirect(url_for("clinical_prediction"))

        flash("Invalid patient name, email, or password.", "error")

    return render_template("patient_login.html")


@app.route("/clinical_prediction", methods=["GET", "POST"])
def clinical_prediction():
    if "patient_id" not in session:
        flash("Please login as patient first.", "error")
        return redirect(url_for("patient_login"))

    if request.method == "POST":
        patient_name = request.form["name"].strip()
        age = request.form["age"]
        typed_symptoms = request.form.get("selected_symptoms", "")
        symptoms = [s.strip() for s in typed_symptoms.split(",") if s.strip() in symptom_columns]

        if not symptoms:
            flash("Please select at least one symptom from the suggestions.", "error")
            return redirect(url_for("clinical_prediction"))

        input_row = [1 if col in symptoms else 0 for col in symptom_columns]
        disease = best_model.predict([input_row])[0]
        confidence, confidence_json = get_confidence(input_row)

        reason = disease_reason(disease, symptoms, best_model_name, best_accuracy, confidence)
        recommendation = disease_recommendation(disease)

        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO predictions(
                patient_id, patient_name, age, symptoms, disease, best_model, accuracy,
                confidence, confidence_json, reason, recommendation
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?)
        """, (
            session["patient_id"], patient_name, age, ", ".join(symptoms), str(disease),
            best_model_name, best_accuracy, confidence, json.dumps(confidence_json),
            reason, recommendation
        ))

        prediction_id = cur.lastrowid
        conn.commit()
        conn.close()

        session["latest_prediction_id"] = prediction_id
        session["latest_disease"] = str(disease)
        session["latest_patient_name"] = patient_name
        session["latest_patient_age"] = age

        return redirect(url_for("prediction_result", prediction_id=prediction_id))

    return render_template("clinical_prediction.html", symptom_columns=symptom_columns)


@app.route("/prediction_result/<int:prediction_id>")
def prediction_result(prediction_id):
    if "patient_id" not in session:
        return redirect(url_for("patient_login"))

    conn = get_db()
    prediction = conn.execute(
        "SELECT * FROM predictions WHERE id=? AND patient_id=?",
        (prediction_id, session["patient_id"])
    ).fetchone()
    conn.close()

    if not prediction:
        flash("Prediction result not found.", "error")
        return redirect(url_for("clinical_prediction"))

    confidence_data = json.loads(prediction["confidence_json"]) if prediction["confidence_json"] else []

    return render_template(
        "prediction_result.html",
        prediction=prediction,
        model_scores=model_scores,
        confidence_data=confidence_data
    )



@app.route("/graph_analysis/<int:prediction_id>")
def graph_analysis(prediction_id):
    if "patient_id" not in session:
        return redirect(url_for("patient_login"))

    conn = get_db()
    prediction = conn.execute(
        "SELECT * FROM predictions WHERE id=? AND patient_id=?",
        (prediction_id, session["patient_id"])
    ).fetchone()
    conn.close()

    if not prediction:
        flash("Graph analysis not found.", "error")
        return redirect(url_for("clinical_prediction"))

    confidence_data = json.loads(prediction["confidence_json"]) if prediction["confidence_json"] else []

    return render_template(
        "graph_analysis.html",
        prediction=prediction,
        model_scores=model_scores,
        confidence_data=confidence_data
    )


@app.route("/appointment", methods=["GET", "POST"])
def appointment():
    if "patient_id" not in session:
        flash("Please login as patient first.", "error")
        return redirect(url_for("patient_login"))

    hospitals, doctors = get_hospital_data()

    conn = get_db()
    prediction = None
    latest_prediction_id = session.get("latest_prediction_id")

    if latest_prediction_id:
        prediction = conn.execute(
            "SELECT * FROM predictions WHERE id=? AND patient_id=?",
            (latest_prediction_id, session["patient_id"])
        ).fetchone()

    if request.method == "POST":
        doctor_id = request.form["doctor_id"]
        date = request.form["date"]
        time = request.form["time"]

        doctor = conn.execute("SELECT * FROM doctors WHERE id=?", (doctor_id,)).fetchone()

        if not doctor:
            conn.close()
            flash("Selected doctor not found.", "error")
            return redirect(url_for("appointment"))

        patient_name = session.get("latest_patient_name", session.get("patient_name", "Patient"))
        patient_age = session.get("latest_patient_age")
        disease = session.get("latest_disease", "Not predicted")
        pred_id = session.get("latest_prediction_id")

        cur = conn.cursor()
        cur.execute("""
            INSERT INTO appointments(
                patient_id, patient_name, patient_age, prediction_id, disease,
                hospital, doctor_id, doctor_name, specialization,
                date, time, status
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            session["patient_id"], patient_name, patient_age, pred_id, disease,
            doctor["hospital"], doctor["id"], doctor["name"], doctor["specialization"],
            date, time, "Booked"
        ))

        appointment_id = cur.lastrowid
        conn.commit()
        conn.close()

        flash("Appointment booked successfully.", "success")
        return redirect(url_for("appointment_success", appointment_id=appointment_id))

    conn.close()

    return render_template(
        "appointment.html",
        doctors=doctors,
        hospitals=hospitals,
        prediction=prediction
    )


@app.route("/appointment_success/<int:appointment_id>")
def appointment_success(appointment_id):
    if "patient_id" not in session:
        return redirect(url_for("patient_login"))

    conn = get_db()
    appointment = conn.execute(
        "SELECT * FROM appointments WHERE id=? AND patient_id=?",
        (appointment_id, session["patient_id"])
    ).fetchone()
    conn.close()

    return render_template("appointment_success.html", appointment=appointment)


@app.route("/patient_appointments")
def patient_appointments():
    if "patient_id" not in session:
        flash("Please login as patient first.", "error")
        return redirect(url_for("patient_login"))

    conn = get_db()
    appointments = conn.execute("""
        SELECT *
        FROM appointments
        WHERE patient_id=?
        ORDER BY created_at DESC
    """, (session["patient_id"],)).fetchall()
    conn.close()

    return render_template("patient_appointments.html", appointments=appointments)


@app.route("/download_appointment/<int:appointment_id>")
def download_appointment(appointment_id):
    if "patient_id" not in session:
        return redirect(url_for("patient_login"))

    conn = get_db()
    a = conn.execute(
        "SELECT * FROM appointments WHERE id=? AND patient_id=?",
        (appointment_id, session["patient_id"])
    ).fetchone()
    conn.close()

    if not a:
        flash("Appointment not found.", "error")
        return redirect(url_for("patient_appointments"))

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(70, height - 70, "Clinical Prediction - Appointment Slip")

    pdf.setFont("Helvetica", 13)
    y = height - 120

    lines = [
        f"Appointment ID: {a['id']}",
        f"Patient Name: {a['patient_name']}",
        f"Patient Age: {a['patient_age'] if a['patient_age'] else '-'}",
        f"Predicted Disease: {a['disease']}",
        f"Hospital: {a['hospital']}",
        f"Doctor Name: {a['doctor_name']}",
        f"Specialization: {a['specialization']}",
        f"Appointment Date: {a['date']}",
        f"Appointment Time: {a['time']}",
        f"Status: {a['status']}",
        f"Booked On: {a['created_at']}",
    ]

    for line in lines:
        pdf.drawString(80, y, line)
        y -= 28

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(80, y - 20, "Note: Please carry this slip during hospital visit.")
    pdf.showPage()
    pdf.save()

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"appointment_{a['id']}.pdf",
        mimetype="application/pdf"
    )


@app.route("/api/hospitals")
def api_hospitals():
    hospitals, doctors = get_hospital_data()
    return jsonify({"hospitals": hospitals, "doctors": doctors})


@app.route("/api/symptoms")
def api_symptoms():
    q = request.args.get("q", "").lower().strip()

    if not q:
        return jsonify([])

    results = [
        s for s in symptom_columns
        if q in s.lower().replace("_", " ") or q in s.lower()
    ]

    return jsonify(results[:8])


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("welcome"))


if __name__ == "__main__":
    app.run(debug=True)

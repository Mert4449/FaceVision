import cv2
import face_recognition
import mediapipe as mp
import sqlite3
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk
from datetime import datetime
from CTkToolTip import CTkToolTip
import io
import json
import csv
import os
import tkinter as tk  # for Menu (context menu)

# --- Database setup ---
conn = sqlite3.connect("faces.db")
cur = conn.cursor()
cur.execute("""CREATE TABLE IF NOT EXISTS faces(
    name TEXT PRIMARY KEY, 
    embedding BLOB
)""")
conn.commit()

# Try to add thumbnail column if not exists
try:
    cur.execute("ALTER TABLE faces ADD COLUMN thumbnail BLOB")
    conn.commit()
except sqlite3.OperationalError:
    pass  # column already exists or table migrated

def save_face(name, emb, thumb_bgr=None):
    # emb: np.ndarray (128,)
    # thumb_bgr: np.ndarray (H,W,3) BGR, optional thumbnail image
    emb_bytes = emb.astype(np.float64).tobytes()
    thumb_bytes = None
    if thumb_bgr is not None:
        # convert to RGB, resize small thumbnail, encode to PNG bytes
        rgb = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((64, 64))
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        thumb_bytes = buf.getvalue()
    cur.execute("INSERT OR REPLACE INTO faces(name, embedding, thumbnail) VALUES(?, ?, ?)", (name, emb_bytes, thumb_bytes))
    conn.commit()

def load_faces():
    cur.execute("SELECT name, embedding, thumbnail FROM faces")
    items = cur.fetchall()
    names, embs, thumbs = [], [], []
    for n, b, t in items:
        names.append(n)
        embs.append(np.frombuffer(b, dtype=np.float64))
        thumbs.append(t)  # may be None
    embs_arr = np.array(embs) if len(embs) > 0 else np.empty((0,128), dtype=np.float64)
    return names, embs_arr, thumbs

known_names, known_embs, known_thumbs = load_faces()

def delete_face(name):
    cur.execute("DELETE FROM faces WHERE name = ?", (name,))
    conn.commit()

def export_faces_csv(path="faces_export.csv"):
    cur.execute("SELECT name, embedding FROM faces")
    rows = cur.fetchall()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name"] + [f"emb_{i}" for i in range(128)])
        for n, b in rows:
            arr = np.frombuffer(b, dtype=np.float64)
            writer.writerow([n] + arr.tolist())

def export_faces_json(path="faces_export.json"):
    cur.execute("SELECT name, embedding FROM faces")
    rows = cur.fetchall()
    data = [{"name": n, "embedding": np.frombuffer(b, dtype=np.float64).tolist()} for n, b in rows]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# --- MediaPipe setup ---
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# --- GUI setup ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
app = ctk.CTk()
app.geometry("1400x900")
app.title("Face Recognition GUI")

# --- Settings state ---
settings = {
    "theme": "dark",
    "log_limit": 200,
    "distance_threshold": 0.6,
}

# --- Onboarding ekranı ---
def init_onboarding():
    onboarding = ctk.CTkToplevel(app)
    onboarding.title("Hoş Geldiniz")
    onboarding.geometry("600x400")
    onboarding.grab_set()

    title_label = ctk.CTkLabel(onboarding, text="Yüz Tanıma Sistemine Hoş Geldiniz", font=('Arial', 25, 'bold'))
    title_label.pack(pady=30)

    desc_label = ctk.CTkLabel(onboarding, text="Bu uygulamada yüz kaydedebilir, silebilir ve tanıyabilirsiniz.\nArayüz geliştirmeleri entegre edildi.", wraplength=500, justify="center")
    desc_label.pack(pady=15)

    start_button = ctk.CTkButton(onboarding, text="Devam", command=onboarding.destroy)
    start_button.pack(pady=20)

init_onboarding()

# --- Status bar ---
status_bar = ctk.CTkFrame(app, height=28)
status_bar.pack(side="bottom", fill="x")
status_label = ctk.CTkLabel(status_bar, text="DB: Connected | Theme: Dark | Faces: 0", anchor="w")
status_label.pack(side="left", padx=10)
right_status_label = ctk.CTkLabel(status_bar, text="Ready", anchor="e")
right_status_label.pack(side="right", padx=10)

def update_status(msg=None):
    faces_count = len(known_names)
    theme = ctk.get_appearance_mode()
    status_label.configure(text=f"DB: Connected | Theme: {theme} | Faces: {faces_count}")
    if msg:
        right_status_label.configure(text=msg)

# --- Left panel (faces list + logs) ---
sidebar = ctk.CTkFrame(app, width=360)
sidebar.pack(side="left", fill="y", padx=10, pady=10)

# Faces section
faces_header = ctk.CTkFrame(sidebar)
faces_header.pack(fill="x", pady=(0,5))
list_label = ctk.CTkLabel(faces_header, text="📋 Saved Faces", font=("Arial", 16, "bold"))
list_label.pack(side="left", padx=5)

search_var = ctk.StringVar()
search_entry = ctk.CTkEntry(faces_header, textvariable=search_var, placeholder_text="Ara...")
search_entry.pack(side="right", padx=5)

stats_label = ctk.CTkLabel(sidebar, text="Total faces: 0")
stats_label.pack(pady=(0,5))

# Scrollable faces list with thumbnails
faces_scroll = ctk.CTkScrollableFrame(sidebar, width=340, height=380)
faces_scroll.pack(pady=5, fill="x")

# Context menu (right-click)
context_menu = tk.Menu(app, tearoff=0)
def context_delete(selected_name):
    if not selected_name:
        return
    delete_face(selected_name)
    log_message(f"🗑 Silindi: {selected_name}", "error")
    refresh_faces_list()

def context_export(selected_name):
    # export single face embedding to json
    cur.execute("SELECT name, embedding FROM faces WHERE name = ?", (selected_name,))
    row = cur.fetchone()
    if row:
        n, b = row
        data = {"name": n, "embedding": np.frombuffer(b, dtype=np.float64).tolist()}
        path = f"face_{n}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        log_message(f"📤 Dışa aktarıldı: {path}", "success")

# Will be populated per-item
selected_face_var = tk.StringVar(value="")

# Logs section
log_label = ctk.CTkLabel(sidebar, text="📝 Logs", font=("Arial", 14, "bold"))
log_label.pack(pady=(10,5))

log_box = ctk.CTkTextbox(sidebar, width=340, height=220)
log_box.pack(pady=5)
log_box.configure(state="disabled")
log_box.tag_config("green", foreground="lightgreen")
log_box.tag_config("red", foreground="tomato")
log_box.tag_config("blue", foreground="skyblue")

log_actions = ctk.CTkFrame(sidebar)
log_actions.pack(fill="x", pady=5)
clear_button = ctk.CTkButton(log_actions, text="🧹 Clear Logs")
clear_button.pack(side="left", padx=5)
export_logs_json_button = ctk.CTkButton(log_actions, text="📄 Export JSON")
export_logs_json_button.pack(side="left", padx=5)
export_logs_csv_button = ctk.CTkButton(log_actions, text="📊 Export CSV")
export_logs_csv_button.pack(side="left", padx=5)

# --- Main area (camera + controls) ---
main_frame = ctk.CTkFrame(app)
main_frame.pack(side="right", expand=True, fill="both", padx=10, pady=10)

top_bar = ctk.CTkFrame(main_frame)
top_bar.pack(fill="x", pady=(5,0))
title_label = ctk.CTkLabel(top_bar, text="🎥 Camera & Controls", font=("Arial", 16, "bold"))
title_label.pack(side="left", padx=10)

video_label = ctk.CTkLabel(main_frame, text="")
video_label.pack(pady=15)

controls_frame = ctk.CTkFrame(main_frame)
controls_frame.pack(pady=10)

entry = ctk.CTkEntry(controls_frame, placeholder_text="Enter name to save")
entry.grid(row=0, column=0, padx=10)

delete_var = ctk.StringVar(value="Select face to delete")
delete_dropdown = ctk.CTkOptionMenu(controls_frame, variable=delete_var, values=[])
delete_dropdown.grid(row=0, column=1, padx=10)

button_frame = ctk.CTkFrame(controls_frame)
button_frame.grid(row=1, column=0, columnspan=2, pady=10)

save_button = ctk.CTkButton(button_frame, text="💾 Save Face")
save_button.grid(row=0, column=0, padx=10)
CTkToolTip(save_button, message="Yeni yüz kaydet")

delete_button = ctk.CTkButton(button_frame, text="🗑 Delete Face")
delete_button.grid(row=0, column=1, padx=10)
CTkToolTip(delete_button, message="Seçili yüzü sil")

theme_button = ctk.CTkButton(button_frame, text="🎨 Toggle Theme")
theme_button.grid(row=0, column=2, padx=10)
CTkToolTip(theme_button, message="Tema değiştir")

pause_button = ctk.CTkButton(button_frame, text="⏯ Pause/Resume")
pause_button.grid(row=0, column=3, padx=10)
CTkToolTip(pause_button, message="Kamerayı duraklat/devam et")

settings_button = ctk.CTkButton(button_frame, text="⚙️ Settings")
settings_button.grid(row=0, column=4, padx=10)
CTkToolTip(settings_button, message="Ayarları aç")

# --- Helper functions ---
log_history = []

def log_message(msg, level="info"):
    global log_history
    timestamp = datetime.now().strftime("[%H:%M:%S]")
    colored_msg = f"{timestamp} {msg}"
    log_history.append((colored_msg, level))
    if len(log_history) > settings["log_limit"]:
        log_history = log_history[-settings["log_limit"]:]

    log_box.configure(state="normal")
    log_box.delete("1.0", "end")
    for line, lvl in log_history:
        tag = "blue"
        if lvl == "success": tag = "green"
        elif lvl == "error": tag = "red"
        log_box.insert("end", line + "\n", tag)
    log_box.see("end")
    log_box.configure(state="disabled")
    update_status("Log updated")

def refresh_faces_list():
    global known_names, known_embs, known_thumbs
    known_names, known_embs, known_thumbs = load_faces()
    # Clear existing items in scroll frame
    for child in faces_scroll.winfo_children():
        child.destroy()

    query = search_var.get().lower().strip()
    for i, name in enumerate(known_names):
        if query and query not in name.lower():
            continue
        item_frame = ctk.CTkFrame(faces_scroll)
        item_frame.pack(fill="x", padx=5, pady=3)

        # thumbnail
        thumb_data = known_thumbs[i]
        if thumb_data:
            pil_img = Image.open(io.BytesIO(thumb_data)).resize((32, 32))
        else:
            # placeholder thumbnail
            pil_img = Image.new("RGB", (32,32), color=(60,60,60))
        tk_img = ImageTk.PhotoImage(pil_img)
        img_label = ctk.CTkLabel(item_frame, text="", image=tk_img)
        img_label.image = tk_img  # keep reference
        img_label.pack(side="left", padx=4)

        name_label = ctk.CTkLabel(item_frame, text=f"{i+1}. {name}")
        name_label.pack(side="left", padx=6)

        # Right-click context menu binding
        def popup_menu(event, face_name=name):
            selected_face_var.set(face_name)
            context_menu.delete(0, "end")
            context_menu.add_command(label="🗑 Sil", command=lambda: context_delete(face_name))
            context_menu.add_command(label="📤 Dışa aktar (JSON)", command=lambda: context_export(face_name))
            context_menu.tk_popup(event.x_root, event.y_root)
        item_frame.bind("<Button-3>", popup_menu)
        name_label.bind("<Button-3>", popup_menu)
        img_label.bind("<Button-3>", popup_menu)

    stats_label.configure(text=f"Total faces: {len(known_names)}")
    delete_dropdown.configure(values=known_names if known_names else ["No faces"])
    if not known_names:
        delete_var.set("No faces")
    else:
        delete_var.set("Select face to delete")
    update_status("Faces refreshed")

search_var.trace("w", lambda *args: refresh_faces_list())

def clear_logs():
    global log_history
    log_history = []
    log_box.configure(state="normal")
    log_box.delete("1.0", "end")
    log_box.configure(state="disabled")
    log_message("🧹 Loglar temizlendi", "info")

def export_logs_json():
    path = "logs_export.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            [{"msg": m, "level": lvl} for m, lvl in log_history],
            f, ensure_ascii=False, indent=2
        )
    log_message(f"📄 Loglar JSON olarak kaydedildi: {path}", "success")

def export_logs_csv():
    path = "logs_export.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_message", "level"])
        for m, lvl in log_history:
            writer.writerow([m, lvl])
    log_message(f"📊 Loglar CSV olarak kaydedildi: {path}", "success")

clear_button.configure(command=clear_logs)
export_logs_json_button.configure(command=export_logs_json)
export_logs_csv_button.configure(command=export_logs_csv)

def toggle_theme():
    current = ctk.get_appearance_mode()
    if current == "Dark":
        ctk.set_appearance_mode("light")
        settings["theme"] = "light"
    else:
        ctk.set_appearance_mode("dark")
        settings["theme"] = "dark"
    update_status("Theme toggled")

def open_settings():
    s = ctk.CTkToplevel(app)
    s.title("Settings")
    s.geometry("420x300")
    s.grab_set()

    theme_label = ctk.CTkLabel(s, text="Tema")
    theme_label.pack(pady=(10,2))
    theme_opt = ctk.CTkOptionMenu(s, values=["dark","light"], command=lambda v: apply_theme(v))
    theme_opt.set(settings["theme"])
    theme_opt.pack(pady=5)

    log_label = ctk.CTkLabel(s, text="Log limiti")
    log_label.pack(pady=(15,2))
    log_entry = ctk.CTkEntry(s, placeholder_text=str(settings["log_limit"]))
    log_entry.insert(0, str(settings["log_limit"]))
    log_entry.pack(pady=5)

    dist_label = ctk.CTkLabel(s, text="Tanıma eşiği (0.4 - 0.8 önerilir)")
    dist_label.pack(pady=(15,2))
    dist_entry = ctk.CTkEntry(s, placeholder_text=str(settings["distance_threshold"]))
    dist_entry.insert(0, str(settings["distance_threshold"]))
    dist_entry.pack(pady=5)

    def save_settings():
        try:
            settings["log_limit"] = int(log_entry.get())
        except:
            pass
        try:
            val = float(dist_entry.get())
            settings["distance_threshold"] = max(0.3, min(1.0, val))
        except:
            pass
        log_message("✅ Ayarlar kaydedildi", "success")
        s.destroy()

    save_btn = ctk.CTkButton(s, text="Kaydet", command=save_settings)
    save_btn.pack(pady=15)

def apply_theme(v):
    settings["theme"] = v
    ctk.set_appearance_mode(v)
    update_status("Theme applied")

# --- Camera loop (kept functional; UI-focused app still shows last frame if needed) ---
# CAP_DSHOW yalnızca Windows'ta var; diğer sistemlerde varsayılan backend kullanılır
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
frame_count = 0
unknown_faces = []
last_faces = []
camera_running = True
last_frame = None

def update_frame():
    global frame_count, unknown_faces, last_faces, last_frame

    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            last_frame = frame
        else:
            # No frame read; keep previous
            pass

    # Show frame if available; otherwise placeholder
    if last_frame is None:
        placeholder = Image.new("RGB", (900, 650), color=(40,40,40))
        imgtk = ImageTk.PhotoImage(placeholder)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)
        app.after(200, update_frame)
        return

    frame_count += 1
    rgb = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)

    # Perform detection sparsely if running
    if camera_running and frame_count % 3 == 0:
        unknown_faces = []
        last_faces = []
        results = detector.process(rgb)
        if results and results.detections:
            h, w, _ = last_frame.shape
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                x1 = max(0, int(bbox.xmin * w))
                y1 = max(0, int(bbox.ymin * h))
                x2 = min(w, int((bbox.xmin + bbox.width) * w))
                y2 = min(h, int((bbox.ymin + bbox.height) * h))
                if x2 <= x1 or y2 <= y1:
                    continue
                face_img_rgb = rgb[y1:y2, x1:x2]
                face_img_bgr = last_frame[y1:y2, x1:x2]
                try:
                    face_small = cv2.resize(face_img_rgb, (150, 150))
                    face_small = np.ascontiguousarray(face_small, dtype=np.uint8)
                    enc = face_recognition.face_encodings(face_small)
                    if enc:
                        emb = enc[0]
                        name = "Unknown"
                        if known_embs.shape[0] > 0:
                            dists = np.linalg.norm(known_embs - emb, axis=1)
                            idx = int(np.argmin(dists))
                            if dists[idx] < settings["distance_threshold"]:
                                name = known_names[idx]
                        last_faces.append((x1, y1, x2, y2, name))
                        if name == "Unknown":
                            unknown_faces.append((emb, face_img_bgr))
                except Exception:
                    pass

    draw_frame = last_frame.copy()
    for (x1, y1, x2, y2, label) in last_faces:
        cv2.rectangle(draw_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(draw_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    img = Image.fromarray(cv2.cvtColor(draw_frame, cv2.COLOR_BGR2RGB))
    img = img.resize((900, 650))
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    app.after(30, update_frame)

update_frame()

# --- Button actions ---
def save_button_callback():
    if unknown_faces:
        name = entry.get().strip()
        if name:
            emb, thumb_bgr = unknown_faces[0]
            save_face(name, emb, thumb_bgr=thumb_bgr)
            entry.delete(0, 'end')
            log_message(f"✅ Saved: {name}", "success")
            refresh_faces_list()
        else:
            log_message("ℹ️ Enter a name before saving.", "info")
    else:
        log_message("ℹ️ No unknown face detected to save.", "info")

def delete_button_callback():
    name = delete_var.get()
    if name and name not in ["No faces", "Select face to delete"]:
        delete_face(name)
        log_message(f"🗑 Deleted: {name}", "error")
        refresh_faces_list()
    else:
        log_message("ℹ️ Select a face to delete from dropdown.", "info")

def toggle_camera():
    global camera_running
    camera_running = not camera_running
    if camera_running:
        log_message("▶️ Kamera devam ediyor", "info")
        update_status("Camera running")
    else:
        log_message("⏸ Kamera duraklatıldı", "info")
        update_status("Camera paused")

def open_settings_and_update():
    open_settings()

save_button.configure(command=save_button_callback)
delete_button.configure(command=delete_button_callback)
theme_button.configure(command=toggle_theme)
pause_button.configure(command=toggle_camera)
settings_button.configure(command=open_settings_and_update)

refresh_faces_list()
update_status("Ready")

app.mainloop()
cap.release()
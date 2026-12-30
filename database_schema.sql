-- Face Recognition Attendance System - Central Database Schema (SQLite / Django)

-- 1. Student Table
CREATE TABLE IF NOT EXISTS attendance_student (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name VARCHAR(150) NOT NULL,
    roll_number VARCHAR(50) NOT NULL UNIQUE,
    student_class VARCHAR(50) NOT NULL DEFAULT 'MCA',
    section VARCHAR(10) NOT NULL DEFAULT 'A',
    course VARCHAR(100) NOT NULL DEFAULT 'MCA',
    gender VARCHAR(15) NOT NULL DEFAULT 'Male',
    email VARCHAR(254) NOT NULL DEFAULT '',
    photo VARCHAR(100) NOT NULL,
    face_encoding TEXT NULL,
    created_at DATETIME NOT NULL
);

-- 2. Teacher Table (Separate)
CREATE TABLE IF NOT EXISTS attendance_teacher (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE REFERENCES auth_user(id) ON DELETE CASCADE,
    teacher_id VARCHAR(50) NOT NULL UNIQUE,
    name VARCHAR(150) NOT NULL,
    subject VARCHAR(120) NOT NULL,
    class_maintained VARCHAR(80) NOT NULL,
    phone VARCHAR(20) NOT NULL,
    created_at DATETIME NOT NULL
);

-- 3. Attendance Table
CREATE TABLE IF NOT EXISTS attendance_attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES attendance_student(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    timestamp DATETIME NOT NULL,
    status VARCHAR(10) NOT NULL DEFAULT 'Present',
    match_percentage REAL NOT NULL DEFAULT 0.0,
    remarks VARCHAR(200) NOT NULL DEFAULT '',
    UNIQUE (student_id, date)
);

-- 4. Settings Table
CREATE TABLE IF NOT EXISTS attendance_systemsettings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cutoff_time TIME NOT NULL DEFAULT '10:00:00',
    updated_by VARCHAR(150) NOT NULL DEFAULT 'admin',
    updated_at DATETIME NOT NULL
);

-- 5. Approval Table
CREATE TABLE IF NOT EXISTS attendance_approvalrequest (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_type VARCHAR(30) NOT NULL,
    student_id INTEGER NULL REFERENCES attendance_student(id) ON DELETE SET NULL,
    unknown_photo VARCHAR(100) NULL,
    details VARCHAR(255) NOT NULL DEFAULT '',
    status VARCHAR(20) NOT NULL DEFAULT 'Pending',
    reason TEXT NOT NULL DEFAULT '',
    admin_name VARCHAR(150) NOT NULL DEFAULT '',
    date DATE NOT NULL,
    created_at DATETIME NOT NULL,
    reviewed_at DATETIME NULL
);

-- 6. Deleted Students Log
CREATE TABLE IF NOT EXISTS attendance_deletedstudentlog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_details VARCHAR(255) NOT NULL,
    roll_number VARCHAR(50) NOT NULL DEFAULT '',
    reason TEXT NOT NULL,
    deleted_by VARCHAR(150) NOT NULL,
    date DATETIME NOT NULL
);

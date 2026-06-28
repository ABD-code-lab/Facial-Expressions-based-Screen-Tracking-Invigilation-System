from django.shortcuts import render, redirect, get_object_or_404
from .models import *
from django.core.mail import send_mail
from datetime import date, datetime
import json
from django.http import JsonResponse,FileResponse
from django.views.decorators.csrf import csrf_exempt
from .models import CheatingEvent, Person
from django.contrib import messages
from django.conf import settings
from rest_framework.decorators import api_view
from rest_framework.response import Response
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
import cv2
import threading
import numpy as np
from deepface import DeepFace
import whisper
import dlib
from io import BytesIO
import base64
from datetime import datetime
from django.db.models import Avg 
import speech_recognition as sr
import time
video_thread_ref = None
audio_thread_ref = None
video_thread = None  # ← ADD THIS
audio_thread = None
# ======================================================================================
#                                PROCTORING STATE & SETUP
# ======================================================================================

# ----------------- Shared State for Proctoring -----------------
proctoring_state = {
    "video_features": {
        "face_count": [],
        "face_center_x": [],
        "face_center_y": [],
        "emotions": [],
        "gaze_x": [],
        "gaze_y": []
    },
    "audio_features": {
        "speaking": [],
        "voice_angry": [],
        "voice_fear": [],
        "transcript": []
    },
    "cheating_score": 0,
    "exam_ended": False,
    "candidate_name": "",
    "organization_email": "",
    "test_id": None
}

# ----------------- Video Setup -----------------
cap = None

# 1. Face detection (Haar Cascade)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 3. dlib for facial landmarks (head movement & gaze)
try:
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    DLIB_AVAILABLE = True
except:
    DLIB_AVAILABLE = False
    print("dlib not available. Install dlib and download shape_predictor_68_face_landmarks.dat")

# 6. Whisper model (speech transcription)
whisper_model = whisper.load_model("small")

# ----------------- Gaze Detection using dlib -----------------
def detect_gaze(face_landmarks):
    """Detect gaze direction from facial landmarks"""
    try:
        left_eye = face_landmarks[36:42]
        right_eye = face_landmarks[42:48]
        left_center = np.mean(left_eye, axis=0)
        right_center = np.mean(right_eye, axis=0)
        gaze_x = (left_center[0] + right_center[0]) / 2
        gaze_y = (left_center[1] + right_center[1]) / 2
        return gaze_x, gaze_y
    except:
        return 0, 0

# ----------------- Head Movement Detection -----------------
def detect_head_movement(landmarks):
    """Detect head movement/rotation"""
    try:
        nose_tip = landmarks[30]
        chin = landmarks[8]
        head_angle = np.arctan2(chin[1] - nose_tip[1], chin[0] - nose_tip[0])
        return head_angle
    except:
        return 0

# ----------------- 2. FER (Facial Expression Recognition) via DeepFace -----------------
def detect_emotions(frame):
    """Detect emotions including fear and surprise"""
    try:
        analysis = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )
        if isinstance(analysis, list):
            analysis = analysis[0]
        emotions = analysis["emotion"]
        return emotions
    except:
        return {"fear": 0, "surprise": 0, "angry": 0}

# ----------------- Face Feature Extraction with all models -----------------
def extract_face_features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    face_count = len(faces)
    
    if face_count == 0:
        return {
            "face_count": 0,
            "center_x": 0,
            "center_y": 0,
            "gaze_x": 0,
            "gaze_y": 0,
            "head_angle": 0,
            "emotions": {"fear": 0, "surprise": 0}
        }
    
    (x, y, w, h) = faces[0]
    center_x = x + w / 2
    center_y = y + h / 2
    
    gaze_x, gaze_y = 0, 0
    head_angle = 0
    
    if DLIB_AVAILABLE:
        dlib_faces = detector(gray)
        if len(dlib_faces) > 0:
            landmarks = predictor(gray, dlib_faces[0])
            landmarks_points = []
            for n in range(0, 68):
                x_land = landmarks.part(n).x
                y_land = landmarks.part(n).y
                landmarks_points.append((x_land, y_land))
            
            gaze_x, gaze_y = detect_gaze(landmarks_points)
            head_angle = detect_head_movement(landmarks_points)
    
    emotions = detect_emotions(frame)
    
    return {
        "face_count": face_count,
        "center_x": center_x,
        "center_y": center_y,
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "head_angle": head_angle,
        "emotions": emotions
    }

# ----------------- 4 & 5. Speaking & Voice Emotion Detection -----------------
class AudioAnalyzer:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        try:
            self.microphone = sr.Microphone()
            self.mic_available = True
        except:
            self.mic_available = False
            print("Microphone not available")
        
    def detect_speaking_and_emotion(self):
        """Detect if candidate is speaking and analyze voice emotion"""
        if not self.mic_available:
            return False, 0, 0, ""
            
        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.listen(source, timeout=2, phrase_time_limit=2)
            
            speaking = True
            
            audio_data = audio.get_wav_data()
            with open("temp_audio.wav", "wb") as f:
                f.write(audio_data)
            
            result = whisper_model.transcribe("temp_audio.wav")
            transcript = result["text"]
            
            voice_angry = 0.1
            voice_fear = 0.05
            
            angry_keywords = ["cheating", "wrong", "no", "stop", "help"]
            fear_keywords = ["scared", "nervous", "worried", "sorry"]
            
            for word in angry_keywords:
                if word in transcript.lower():
                    voice_angry += 0.3
            
            for word in fear_keywords:
                if word in transcript.lower():
                    voice_fear += 0.3
            
            return speaking, min(voice_angry, 1), min(voice_fear, 1), transcript
            
        except:
            return False, 0, 0, ""

# ----------------- Video Loop with all features -----------------
last_looking_away_state = False
last_multiple_faces_state = False
last_speaking_state = False

def video_loop():
    global proctoring_state, cap, last_looking_away_state, last_multiple_faces_state
    
    while not proctoring_state.get("exam_ended", False):
        if cap is None or not cap.isOpened():
            break
        
        ret, frame = cap.read()
        if not ret:
            continue
        
        face_data = extract_face_features(frame)
        
        # Store raw ML data
        proctoring_state["video_features"]["face_count"].append(face_data["face_count"])
        proctoring_state["video_features"]["face_center_x"].append(face_data["center_x"])
        proctoring_state["video_features"]["face_center_y"].append(face_data["center_y"])
        proctoring_state["video_features"]["gaze_x"].append(face_data["gaze_x"])
        proctoring_state["video_features"]["gaze_y"].append(face_data["gaze_y"])
        proctoring_state["video_features"]["emotions"].append(face_data["emotions"])
        
        try:
            candidate = Person.objects.get(username=proctoring_state.get("candidate_name", ""))
            
            # Only log when looking away STARTS (not every frame)
            current_looking_away = (face_data["face_count"] == 0)
            if current_looking_away and not last_looking_away_state:
                CheatingEvent.objects.create(
                    candidate=candidate,
                    event="Looking Away"
                )
            last_looking_away_state = current_looking_away
            
            # Only log when multiple faces STARTS
            current_multiple_faces = (face_data["face_count"] > 1)
            if current_multiple_faces and not last_multiple_faces_state:
                CheatingEvent.objects.create(
                    candidate=candidate,
                    event="Multiple Faces"
                )
            last_multiple_faces_state = current_multiple_faces
            
            # Log fear expression (keep as is, but maybe add cooldown)
            if face_data["emotions"].get("fear", 0) > 0.5:
                # Check if last fear log was more than 5 seconds ago
                # You can implement a cooldown dictionary for this
                CheatingEvent.objects.create(
                    candidate=candidate,
                    event="Fear Expression"
                )
            
        except Person.DoesNotExist:
            pass
        except Exception as e:
            print(f"Video loop error: {e}")
        
        time.sleep(0.5)

# Audio loop thread
audio_analyzer = AudioAnalyzer()

def audio_loop():
    global proctoring_state
    
    while not proctoring_state.get("exam_ended", False):
        try:
            speaking, voice_angry, voice_fear, transcript = audio_analyzer.detect_speaking_and_emotion()
            
            proctoring_state["audio_features"]["speaking"].append(speaking)
            proctoring_state["audio_features"]["voice_angry"].append(voice_angry)
            proctoring_state["audio_features"]["voice_fear"].append(voice_fear)
            proctoring_state["audio_features"]["transcript"].append(transcript)
            
            try:
                candidate = Person.objects.get(username=proctoring_state.get("candidate_name", ""))
                
                # ML Decision: Speaking detected
                if speaking:
                    CheatingEvent.objects.create(
                        candidate=candidate,
                        event="Speaking Detected"
                    )
                
                # ML Decision: Voice Anger (ML model says > 0.5)
                if voice_angry > 0.5:
                    CheatingEvent.objects.create(
                        candidate=candidate,
                        event="Voice Anger"
                    )
                
                # ML Decision: Voice Fear (ML model says > 0.5)
                if voice_fear > 0.5:
                    CheatingEvent.objects.create(
                        candidate=candidate,
                        event="Voice Fear"
                    )
            except Person.DoesNotExist:
                pass
            except Exception as e:
                print(f"Audio loop error: {e}")
            
        except Exception as e:
            print(f"Audio loop error: {e}")
        
        # Small delay to prevent overwhelming
        time.sleep(1)
# ----------------- Generate PDF Report -----------------
def generate_pdf_report(cheating_score, video_features, audio_features, candidate_name, test_name):
    """Generate PDF directly from ML model results"""
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # Starting Y position from top
    y = height - 50
    
    # Title
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, y, "Proctoring Report")
    y -= 30
    
    # Candidate info
    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, y, f"Candidate: {candidate_name}")
    y -= 20
    pdf.drawString(50, y, f"Test: {test_name}")
    y -= 20
    pdf.drawString(50, y, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 30
    
    # Cheating Score
    pdf.setFont("Helvetica-Bold", 16)
    pdf.setFillColor(colors.red if cheating_score > 50 else colors.green)
    pdf.drawString(50, y, f"Cheating Score: {cheating_score}/100")
    y -= 40
    pdf.setFillColor(colors.black)
    
    # Calculate violations from ML data directly
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Violations Detected:")
    y -= 25
    
    tab_switches = len([x for x in audio_features.get("transcript", []) if "tab" in x.lower()])
    multiple_faces = sum(1 for x in video_features.get("face_count", []) if x > 1)
    looking_away = sum(1 for x in video_features.get("face_count", []) if x == 0)
    speaking = sum(audio_features.get("speaking", []))
    fear_exp = sum(1 for em in video_features.get("emotions", []) if em.get("fear", 0) > 0.5)
    voice_anger = np.mean(audio_features.get("voice_angry", [0])) * 100
    
    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, y, f"• Tab Switches: {tab_switches}")
    y -= 20
    pdf.drawString(50, y, f"• Multiple Faces: {multiple_faces}")
    y -= 20
    pdf.drawString(50, y, f"• Looking Away: {looking_away}")
    y -= 20
    pdf.drawString(50, y, f"• Speaking Detected: {speaking}")
    y -= 20
    pdf.drawString(50, y, f"• Fear Expressions: {fear_exp}")
    y -= 20
    pdf.drawString(50, y, f"• Voice Anger: {voice_anger:.1f}%")
    
    pdf.save()
    buffer.seek(0)
    return buffer

# ======================================================================================
#                                   Authentication
# ======================================================================================

def register(request):
    error = ""

    if request.method == 'POST':
        username = request.POST.get('username').strip()
        email = request.POST.get('email').strip()
        password = request.POST.get('password')
        confirm_password = request.POST.get('confirm_password')
        role = request.POST.get('role')

        if password != confirm_password:
            error = "Passwords do not match."
        elif Person.objects.filter(username=username).exists():
            error = "Username already exists."
        elif Person.objects.filter(email=email).exists():
            error = "Email already exists."
        else:
            person = Person(username=username, email=email, role=role)
            person.set_password(password)
            person.save()

            subject = "Account Registration Successful"
            message = f"""
                Hello {username},

                You have been successfully registered in the Online Examination System.

                Your Login Credentials:
                ---------------------------------
                Username: {username}
                Password: {password}
                Role: {role}
                ---------------------------------

                Login here:
                http://127.0.0.1:8000/login/

                For security, please change your password after login.

                Best Regards,
                System Administrator
            """

            send_mail(
                subject,
                message,
                settings.EMAIL_HOST_USER,
                [email],
                fail_silently=False,
            )

            return redirect('login')

    return render(request, 'register.html', {'error': error})

def login_view(request):
    error = ""
    if request.method == 'POST':
        username = request.POST.get('username').strip()
        password = request.POST.get('password')

        try:
            person = Person.objects.get(username=username)
            if person.check_password(password):
                request.session['user_id'] = person.id
                request.session['role'] = person.role
                if person.role == 'admin':
                    return redirect('admin_dashboard')
                elif person.role == 'organization':
                    return redirect('organization_dashboard')
                else:
                    return redirect('candidate_dashboard')
            else:
                error = "Invalid password."
        except Person.DoesNotExist:
            error = "User does not exist."

    return render(request, 'login.html', {'error': error})

def logout_view(request):
    request.session.flush()
    return redirect('login')

# ======================================================================================
#                                   Home Page
# ======================================================================================

def home(req):
    return render(req, 'home.html')

# ======================================================================================
#                                   Dashboards
# ======================================================================================
#                                      Admin
# ======================================================================================

def admin_dashboard(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    organizations = Person.objects.filter(role='organization')
    candidates = Person.objects.filter(role='candidate')

    has_new = OrganizationPayment.objects.filter(payment_status='pending').count()
    has_new_candidate = CandidateDetail.objects.all().count()

    tests = Test.objects.all().count()

    current_date = date.today()   

    user = Person.objects.get(id=request.session['user_id'])

    context = {
        'total_organizations': organizations.count(),
        'total_candidates': candidates.count(),
        'ongoing_tests': 5,
        'organizations': organizations,
        'candidates': candidates,
        'has_new': has_new,
        'has_new_candidate': has_new_candidate,
        'tests': tests,
        'current_date': current_date,
        'username': user.username,
    }
    return render(request, 'admin_dashboard.html', context)

# ======================================================================================
#                           Admin -> Actions for Organizations
# ======================================================================================

def view_organizations(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    organizations = Person.objects.filter(role='organization')
    tests = Test.objects.all().count()
    candidates = Person.objects.filter(role='candidate').count()

    return render(request, 'organizations_list.html', {'organizations': organizations, 'tests': tests, 'candidates': candidates})

def delete_organization(request, org_id):
    if request.session.get('role') != 'admin':
        return redirect('login')

    org = get_object_or_404(Person, id=org_id, role='organization')
    print(f"Organization username: {org.username}")
    from .models import OrganizationPayment
    count = OrganizationPayment.objects.filter(org_name=org.username).count()
    print(f"Found {count} payment records for {org.username}")
    
    # Update payment records
    updated = OrganizationPayment.objects.filter(org_name=org.username).update(record_status='inactive')
    print(f"Updated {updated} records")
    org.is_active = False   # 👈 SOFT DELETE
    from .models import OrganizationPayment
    OrganizationPayment.objects.filter(org_name=org.username).update(record_status='inactive')
    org.save()
    return redirect('view_organizations')

# ======================================================================================
#                           Admin -> Actions for Candidates
# ======================================================================================

def view_candidates(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    # Get filter parameter from URL (default: 'all')
    status_filter = request.GET.get('status', 'all')
    
    # Base queryset
    candidates = Person.objects.filter(role='candidate')
    
    # Apply filter based on status parameter
    if status_filter == 'active':
        candidates = candidates.filter(is_active=True)
    elif status_filter == 'inactive':
        candidates = candidates.filter(is_active=False)
    # else 'all' - show both active and inactive (no filter)
    
    tests = Test.objects.all().count()
    
    # Calculate counts for stats cards
    active_candidates = Person.objects.filter(role='candidate', is_active=True).count()
    inactive_candidates = Person.objects.filter(role='candidate', is_active=False).count()
    
    context = {
        'candidates': candidates,
        'tests': tests,
        'active_candidates': active_candidates,
        'inactive_candidates': inactive_candidates,
        'current_filter': status_filter,
    }
    
    return render(request, 'candidates_list.html', context)

def delete_candidate(request, candidate_id):
    if request.session.get('role') != 'admin':
        return redirect('login')

    candidate = get_object_or_404(Person, id=candidate_id, role='candidate')
    candidate.is_active = False   # 👈 SOFT DELETE
    candidate.save()
    return redirect('view_candidates')

# ======================================================================================
#                      Admin -> Actions for Payment's Verifications
# ======================================================================================

def admin_payment_list(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    payments = OrganizationPayment.objects.all().order_by('-created_at') 
    
    if request.method == "POST":
        payment_id = request.POST.get('payment_id')
        selected_status = request.POST.get('payment_status')
        action = request.POST.get('action')

        payment = get_object_or_404(OrganizationPayment, id=payment_id)
        if action == 'update_payment_status':
            payment.payment_status = selected_status
            payment.save()
        
        return redirect('admin_payment_list')

    context = {
        'payments': payments,
    }
    return render(request, 'admin_payment_list.html', context)
# ======================================================================================
#                        Admin -> Actions for Newly Added Candidates
# ======================================================================================

def candidate_list(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    candidates = CandidateDetail.objects.all().order_by('-cur_t')

    context = {
        'candidates': candidates
    }

    return render(request, 'new_candidate_list.html', context)

def delete_new_candidate(request, candidate_id):
    if request.session.get('role') != 'admin':  
        return redirect('login')

    candidate = get_object_or_404(CandidateDetail, id=candidate_id)
    candidate.delete()
    return redirect('admin-dashboard/new-candidates')

# ======================================================================================
#                        Admin -> Actions for Assigning Candidates
# ======================================================================================

def assign_candidate(request):
    if request.session.get('role') != 'admin':
        return redirect('login')

    organizations = Person.objects.filter(role='organization')
    candidates = Person.objects.filter(role='candidate')

    if request.method == "POST":
        org_id = request.POST.get('organization')
        candidate_id = request.POST.get('candidate')

        org = Person.objects.get(id=org_id)
        candidate = Person.objects.get(id=candidate_id)

        Assignment.objects.create(
            organization=org,
            candidate=candidate
        )

        subject = "You have been assigned to an organization"
        message = f"""
Hello {candidate.username},

You have been assigned to {org.username}.
Your login credentials are:

Username: {candidate.username}
Password: {candidate.password}

Login here: http://127.0.0.1:8000/login/

Regards,
Admin
"""
        send_mail(subject, message, settings.EMAIL_HOST_USER, [candidate.email], fail_silently=False)

        return redirect('assignments_list')

    context = {
        'organizations': organizations,
        'candidates': candidates,
    }
    return render(request, 'assign_candidate.html', context)

def assignments_list(request):
    if request.session.get('role') != 'admin':
        return redirect('login')
    
    organizations = Person.objects.filter(role='organization').count()
    candidates = Person.objects.filter(role='candidate').count()

    assignments = Assignment.objects.all()
    return render(request, 'assignments_list.html', {'assignments': assignments, 'organizations': organizations, 'candidates': candidates})

# ======================================================================================
#                                   Dashboards
# ======================================================================================  
#                                  Organization
# ======================================================================================

def organization_dashboard(request):
    if request.session.get('role') != 'organization':
        return redirect('login')

    current_date = date.today()  

    user = Person.objects.get(id=request.session['user_id'])

    org_id = request.session.get('user_id')
    assignments = Assignment.objects.filter(organization_id=org_id)
    total_candidates = assignments.count()

    tests = Test.objects.filter(organization_id=org_id)
    total_tests = tests.count()

    org = Person.objects.get(id=request.session['user_id'])
    org_tests = Test.objects.filter(organization=org)
    results = org_tests.count()

    assignments = Assignment.objects.filter(organization_id=org_id)
    candidates = [a.candidate for a in assignments]

    context = {
        'current_date': current_date,
        'username': user.username,
        'total_candidates': total_candidates,
        'total_tests': total_tests,
        'results': results,
        'candidates': candidates,
    }

    return render(request, 'organization_dashboard.html', context)

def live_tracking(request):
    live_tests = []
    org_id = request.session.get('user_id')

    live_tests = Test.objects.filter(
        organization_id=org_id,
        status=True
    )

    context = {
        'live_tests': live_tests,
    }

    return render(request, 'live_tracking.html', context)

def org_candidates(request):
    if request.session.get('role') != 'organization':
        return redirect('login')

    org_id = request.session.get('user_id')
    assignments = Assignment.objects.filter(organization_id=org_id)
    candidates = [a.candidate for a in assignments]

    user = Person.objects.get(id=request.session['user_id'])

    tests = Test.objects.filter(organization_id=org_id)
    total_tests = tests.count()

    org = Person.objects.get(id=request.session['user_id'])
    org_tests = Test.objects.filter(organization=org)
    results = org_tests.count()

    return render(request, 'org_candidates.html', {'candidates': candidates, 'username': user.username, 'total_tests': total_tests, 'results': results})

# ======================================================================================
#                        Organization -> Actions for Payment
# ======================================================================================

def organization_payment(request):
    org_username = request.session.get('username')
    if request.method == "POST":
        org_name = request.POST.get('org_name')
        org_email = request.POST.get('org_email')
        receipt = request.FILES.get('receipt')
        
        OrganizationPayment.objects.create(
            org_name=org_name,  
            org_email=org_email,
            receipt=receipt,
            payment_status='pending',  # Default payment status
            record_status='active'     # Default record status
        )
        
        return render(request, 'payment_success.html')
    
    return render(request, 'organization_payment.html')

# ======================================================================================
#                        Organization -> Actions for Adding Candidate
# ======================================================================================

def add_candidate(request):
    if request.session.get('role') != 'organization':
        return redirect('login')

    if request.method == "POST":
        org_name = request.POST.get('org_n')
        candidate_name = request.POST.get('can_n')
        candidate_email = request.POST.get('can_e')

        CandidateDetail.objects.create(
            org_n=org_name,
            can_n=candidate_name,
            can_e=candidate_email
        )

        return redirect('add_candidate')  

    return render(request, 'add_candidate.html')

def create_test(request):
    if request.method == "POST":
        title = request.POST.get("title")
        duration = request.POST.get("duration")

        org = Person.objects.get(id=request.session['user_id'])

        test = Test.objects.create(
            organization=org,
            title=title,
            duration=duration
        )

        return redirect('add_question', test.id)

    return render(request, "create_test.html")

def add_question(request, test_id):
    test = Test.objects.get(id=test_id)

    if request.method == "POST":
        MCQQuestion.objects.create(
            test=test,
            question=request.POST.get("question"),
            option_a=request.POST.get("option_a"),
            option_b=request.POST.get("option_b"),
            option_c=request.POST.get("option_c"),
            option_d=request.POST.get("option_d"),
            correct_option=request.POST.get("correct_option")
        )

    questions = MCQQuestion.objects.filter(test=test)

    return render(request, "add_question.html", {"test": test, "questions": questions})

def tests_list(request):
    if request.session.get('role') != 'organization':
        return redirect('login')

    org_id = request.session.get('user_id')
    tests = Test.objects.filter(organization_id=org_id)

    context = {
        "tests": tests
    }

    return render(request, "tests_list.html", context)

def results_list(request):
    if request.session.get('role') != 'organization':
        return redirect('login')

    org = Person.objects.get(id=request.session['user_id'])
    org_tests = Test.objects.filter(organization=org)
    results = MCQAttempt.objects.filter(test__in=org_tests).order_by('-submitted_at')

    return render(request, "results.html", {"results": results})

def test_questions(request, test_id):
    if request.session.get('role') != 'organization':
        return redirect('login')

    org_id = request.session.get('user_id')
    test = Test.objects.get(id=test_id, organization_id=org_id)
    questions = MCQQuestion.objects.filter(test=test)

    context = {
        "test": test,
        "questions": questions
    }

    return render(request, "test_questions.html", context)

def org_monitor_test(request, test_id):
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    return redirect('video_call', room_name=str(test_id))

# ======================================================================================
#                                   Dashboards
# ======================================================================================
#                                   Candidate
# ======================================================================================

def candidate_dashboard(request):
    if request.session.get('role') != 'candidate':
        return redirect('login')
    return render(request, 'candidate_dashboard.html')

def candidate_tests_list(request):
    if request.session.get('role') != 'candidate':
        return redirect('login')

    candidate = Person.objects.get(id=request.session['user_id'])

    try:
        assignment = Assignment.objects.get(candidate=candidate)
        candidate_org = assignment.organization
    except Assignment.DoesNotExist:
        candidate_org = None

    if candidate_org:
        tests = Test.objects.filter(organization=candidate_org)
    else:
        tests = []

    context = {
        'tests': tests
    }
    return render(request, 'candidate_tests_list.html', context)

# ======================================================================================
#                    PROCTORING API ENDPOINTS (for live tracking)
# ======================================================================================
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import json

@csrf_exempt
@require_http_methods(["POST"])
def start_proctoring(request):
    """Start video/audio proctoring for a test"""
    global video_thread, audio_thread, proctoring_state, cap, video_thread_ref, audio_thread_ref
    
    print("=" * 50)
    print("START PROCTORING CALLED")
    print(f"Session ID: {request.session.session_key}")
    print(f"Session user_id: {request.session.get('user_id')}")
    print(f"POST data: {request.POST}")
    print(f"Body: {request.body}")
    print("=" * 50)
    
    # Get user_id from session
    user_id = request.session.get('user_id')
    
    if not user_id:
        # Try to get from POST data
        try:
            data = json.loads(request.body.decode('utf-8'))
            user_id = data.get('user_id')
            print(f"Got user_id from body: {user_id}")
        except:
            pass
    
    if not user_id:
        return JsonResponse({"error": "User not authenticated"}, status=401)
    
    # Get test_id
    try:
        data = json.loads(request.body.decode('utf-8'))
        test_id = data.get('test_id')
        candidate_name = data.get('candidate_name')
    except:
        return JsonResponse({"error": "Invalid request body"}, status=400)
    
    if not test_id:
        return JsonResponse({"error": "test_id required"}, status=400)
    
    # Get candidate and organization
    try:
        candidate = Person.objects.get(id=user_id)
        test = Test.objects.get(id=test_id)
        
        # Get candidate's organization
        try:
            assignment = Assignment.objects.get(candidate=candidate)
            org_email = assignment.organization.email
        except:
            org_email = settings.EMAIL_HOST_USER
    except (Person.DoesNotExist, Test.DoesNotExist) as e:
        return JsonResponse({"error": str(e)}, status=404)
    
    # Initialize camera
    if cap is None or not cap.isOpened():
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Use DirectShow on Windows
            if not cap.isOpened():
                return JsonResponse({"error": "Could not open camera"}, status=500)
        except:
            return JsonResponse({"error": "Camera not available"}, status=500)
    
    # Reset state
    proctoring_state = {
        "video_features": {
            "face_count": [],
            "face_center_x": [],
            "face_center_y": [],
            "emotions": [],
            "gaze_x": [],
            "gaze_y": []
        },
        "audio_features": {
            "speaking": [],
            "voice_angry": [],
            "voice_fear": [],
            "transcript": []
        },
        "cheating_score": 0,
        "exam_ended": False,
        "candidate_name": candidate_name or candidate.username,
        "organization_email": org_email,
        "test_id": test_id
    }
    
    # Start video thread if not running
    if video_thread_ref is None or not video_thread_ref.is_alive():
        video_thread_ref = threading.Thread(target=video_loop, daemon=True)
        video_thread_ref.start()
    
    # Start audio thread if not running
    if audio_thread_ref is None or not audio_thread_ref.is_alive():
        audio_thread_ref = threading.Thread(target=audio_loop, daemon=True)
        audio_thread_ref.start()
    
    return JsonResponse({
        "status": "proctoring started",
        "test_id": test_id,
        "candidate": candidate.username,
        "message": "Camera and microphone monitoring active"
    })


@csrf_exempt
@require_http_methods(["POST"])
def stop_proctoring(request):
    """Stop proctoring, generate PDF, and save for organization"""
    global proctoring_state, cap, video_thread_ref, audio_thread_ref
    
    print("=" * 50)
    print("STOP PROCTORING CALLED")
    print(f"Session ID: {request.session.session_key}")
    print(f"Session user_id: {request.session.get('user_id')}")
    print("=" * 50)
    
    # Get user_id from session
    user_id = request.session.get('user_id')
    
    if not user_id:
        try:
            data = json.loads(request.body.decode('utf-8')) if request.body else {}
            user_id = data.get('user_id')
        except:
            pass
    
    if not user_id:
        return JsonResponse({"error": "User not authenticated"}, status=401)
    
    # Check if proctoring is active
    if not proctoring_state.get("test_id"):
        return JsonResponse({"status": "no_active_session", "message": "No active proctoring session"}, status=200)
    
    proctoring_state["exam_ended"] = True
    
    # Wait for threads to finish
    if video_thread_ref and video_thread_ref.is_alive():
        video_thread_ref.join(timeout=2)
    if audio_thread_ref and audio_thread_ref.is_alive():
        audio_thread_ref.join(timeout=2)
    
    # Release camera
    if cap:
        cap.release()
        cap = None
    
    video = proctoring_state["video_features"]
    audio = proctoring_state["audio_features"]
    
    # Get violation counts from database
    try:
        candidate = Person.objects.get(id=user_id)
        test = Test.objects.get(id=proctoring_state["test_id"])
        
        cheating_events = CheatingEvent.objects.filter(candidate=candidate)
        tab_switches = cheating_events.filter(event="Tab Switch").count()
        multiple_faces = cheating_events.filter(event="Multiple Faces").count()
        looking_away = cheating_events.filter(event="Looking Away").count()
        fear_expressions = cheating_events.filter(event="Fear Expression").count()
        speaking = cheating_events.filter(event="Speaking Detected").count()
        voice_anger = cheating_events.filter(event="Voice Anger").count()
        voice_fear = cheating_events.filter(event="Voice Fear").count()
    except (Person.DoesNotExist, Test.DoesNotExist) as e:
        return JsonResponse({"error": str(e)}, status=404)
    
    # ========== CALCULATE CHEATING SCORE WITH ALL VIOLATIONS ==========
    cheating_score = 0
    
    # 1. Tab Switches penalty (EACH tab switch adds points)
    # 10 points per tab switch, max 40 points
    cheating_score += min(tab_switches * 10, 40)
    print(f"Tab Switches: {tab_switches} -> +{min(tab_switches * 10, 40)} points")
    
    # 2. Multiple faces penalty (EACH occurrence adds points)
    # 15 points per multiple face event, max 45 points
    cheating_score += min(multiple_faces * 15, 45)
    print(f"Multiple Faces: {multiple_faces} -> +{min(multiple_faces * 15, 45)} points")
    
    # 3. Looking away penalty (EACH occurrence adds points)
    # 5 points per looking away event, max 30 points
    cheating_score += min(looking_away * 5, 30)
    print(f"Looking Away: {looking_away} -> +{min(looking_away * 5, 30)} points")
    
    # 4. Fear expressions penalty
    # 8 points per fear expression, max 25 points
    cheating_score += min(fear_expressions * 8, 25)
    print(f"Fear Expressions: {fear_expressions} -> +{min(fear_expressions * 8, 25)} points")
    
    # 5. Speaking detected penalty
    # 12 points per speaking event, max 35 points
    cheating_score += min(speaking * 12, 35)
    print(f"Speaking: {speaking} -> +{min(speaking * 12, 35)} points")
    
    # 6. Voice anger penalty
    # 15 points per angry voice event, max 30 points
    cheating_score += min(voice_anger * 15, 30)
    print(f"Voice Anger: {voice_anger} -> +{min(voice_anger * 15, 30)} points")
    
    # 7. Voice fear penalty
    # 10 points per fear voice event, max 25 points
    cheating_score += min(voice_fear * 10, 25)
    print(f"Voice Fear: {voice_fear} -> +{min(voice_fear * 10, 25)} points")
    
    # 8. Gaze/movement analysis (from video features)
    if len(video["gaze_x"]) > 10:
        gaze_variance = np.var(video["gaze_x"]) + np.var(video["gaze_y"])
        if gaze_variance > 500:
            cheating_score += 15
            print(f"Gaze Variance: {gaze_variance:.2f} -> +15 points")
    
    # Cap the score at 100
    final_cheating_score = min(int(cheating_score), 100)
    proctoring_state["cheating_score"] = final_cheating_score
    
    print(f"\n{'='*50}")
    print(f"FINAL CHEATING SCORE: {final_cheating_score}/100")
    print(f"{'='*50}\n")
    
    # Generate PDF with violations
    pdf_buffer = generate_pdf_report(
        final_cheating_score,
        video,
        audio,
        candidate.username,
        test.title,
        {
            "tab_switches": tab_switches,
            "multiple_faces": multiple_faces,
            "looking_away": looking_away,
            "fear_expressions": fear_expressions,
            "speaking": speaking,
            "voice_anger": voice_anger,
            "voice_fear": voice_fear
        }
    )
    
    # Save PDF to database
    from django.core.files.base import ContentFile
    
    pdf_content = pdf_buffer.getvalue()
    pdf_filename = f"proctoring_report_{candidate.username}_{test.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    
    report = ProctoringReport(
        candidate=candidate,
        test=test,
        cheating_score=final_cheating_score
    )
    report.pdf_file.save(pdf_filename, ContentFile(pdf_content))
    report.save()
    
    print(f"✅ Report saved! ID: {report.id}, Score: {final_cheating_score}")
    
    # Reset thread references
    video_thread_ref = None
    audio_thread_ref = None
    
    return JsonResponse({
        "status": "success",
        "cheating_score": final_cheating_score,
        "report_id": report.id,
        "violations": {
            "tab_switches": tab_switches,
            "multiple_faces": multiple_faces,
            "looking_away": looking_away,
            "fear_expressions": fear_expressions,
            "speaking": speaking,
            "voice_anger": voice_anger,
            "voice_fear": voice_fear
        }
    })
def generate_pdf_report(cheating_score, video_features, audio_features, candidate_name, test_name, violations=None):
    """Generate professional PDF report from ML model results"""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.pdfgen import canvas
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_RIGHT
    from reportlab.platypus import Table, TableStyle
    from io import BytesIO
    from datetime import datetime
    import numpy as np
    
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # ========== HEADER WITH LOGO AREA ==========
    # Top border line
    pdf.setStrokeColor(colors.HexColor('#4f46e5'))
    pdf.setLineWidth(3)
    pdf.line(50, height - 40, width - 50, height - 40)
    
    # Title
    pdf.setFont("Helvetica-Bold", 24)
    pdf.setFillColor(colors.HexColor('#1e293b'))
    pdf.drawString(50, height - 65, "PROCTORING REPORT")
    
    # Subtitle
    pdf.setFont("Helvetica", 10)
    pdf.setFillColor(colors.HexColor('#64748b'))
    pdf.drawString(50, height - 80, "AI-Powered Examination Integrity Report")
    
    # Report ID
    pdf.setFont("Helvetica", 9)
    pdf.drawRightString(width - 50, height - 65, f"Report ID: {datetime.now().strftime('%Y%m%d%H%M%S')}")
    pdf.drawRightString(width - 50, height - 80, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    y = height - 120
    
    # ========== CANDIDATE INFORMATION SECTION ==========
    # Section background
    pdf.setFillColor(colors.HexColor('#f8fafc'))
    pdf.rect(50, y - 10, width - 100, 85, fill=1, stroke=0)
    
    pdf.setFont("Helvetica-Bold", 11)
    pdf.setFillColor(colors.HexColor('#475569'))
    pdf.drawString(60, y + 5, "CANDIDATE INFORMATION")
    
    pdf.setFont("Helvetica", 10)
    pdf.setFillColor(colors.HexColor('#1e293b'))
    pdf.drawString(60, y - 15, f"Name: {candidate_name}")
    pdf.drawString(60, y - 32, f"Test: {test_name}")
    
    # Status badge
    status = "COMPLETED"
    pdf.setFillColor(colors.HexColor('#10b981'))
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(width - 150, y - 15, f"Status: {status}")
    
    y -= 100
    
    # ========== CHEATING SCORE CARD ==========
    # Score card background
    if cheating_score > 70:
        card_color = colors.HexColor('#fef2f2')
        border_color = colors.HexColor('#ef4444')
        score_color = colors.HexColor('#dc2626')
        risk_level = "HIGH RISK"
        risk_color = colors.HexColor('#ef4444')
    elif cheating_score > 40:
        card_color = colors.HexColor('#fffbeb')
        border_color = colors.HexColor('#f59e0b')
        score_color = colors.HexColor('#d97706')
        risk_level = "MEDIUM RISK"
        risk_color = colors.HexColor('#f59e0b')
    else:
        card_color = colors.HexColor('#f0fdf4')
        border_color = colors.HexColor('#22c55e')
        score_color = colors.HexColor('#16a34a')
        risk_level = "LOW RISK"
        risk_color = colors.HexColor('#22c55e')
    
    # Card
    pdf.setFillColor(card_color)
    pdf.roundRect(50, y - 80, width - 100, 90, 10, fill=1, stroke=0)
    pdf.setStrokeColor(border_color)
    pdf.setLineWidth(2)
    pdf.roundRect(50, y - 80, width - 100, 90, 10, fill=0, stroke=1)
    
    # Score label
    pdf.setFont("Helvetica-Bold", 11)
    pdf.setFillColor(colors.HexColor('#475569'))
    pdf.drawString(60, y - 50, "AI CHEATING SCORE")
    
    # Big score number
    pdf.setFont("Helvetica-Bold", 36)
    pdf.setFillColor(score_color)
    pdf.drawString(60, y - 75, f"{cheating_score}")
    pdf.setFont("Helvetica", 12)
    pdf.drawString(130, y - 65, "/ 100")
    
    # Risk level badge
    pdf.setFillColor(risk_color)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(width - 180, y - 55, risk_level)
    
    y -= 110
    
    # ========== VIOLATIONS TABLE ==========
    pdf.setFont("Helvetica-Bold", 14)
    pdf.setFillColor(colors.HexColor('#1e293b'))
    pdf.drawString(50, y - 10, "VIOLATIONS DETECTED")
    
    # Divider line
    pdf.setStrokeColor(colors.HexColor('#e2e8f0'))
    pdf.setLineWidth(1)
    pdf.line(50, y - 20, width - 50, y - 20)
    
    y -= 40
    
    # Prepare violation data
    if violations:
        tab_switches = violations.get('tab_switches', 0)
        multiple_faces = violations.get('multiple_faces', 0)
        looking_away = violations.get('looking_away', 0)
        fear_expressions = violations.get('fear_expressions', 0)
        speaking = violations.get('speaking', 0)
        voice_anger = violations.get('voice_anger', 0)
        voice_fear = violations.get('voice_fear', 0)
    else:
        tab_switches = len([x for x in audio_features.get("transcript", []) if "tab" in x.lower()])
        multiple_faces = sum(1 for x in video_features.get("face_count", []) if x > 1)
        looking_away = sum(1 for x in video_features.get("face_count", []) if x == 0)
        speaking = sum(audio_features.get("speaking", []))
        fear_expressions = sum(1 for em in video_features.get("emotions", []) if em.get("fear", 0) > 0.6)
        voice_anger = np.mean(audio_features.get("voice_angry", [0])) * 100
    
    # Create table data
    violation_data = [
        ["Violation Type", "Count", "Severity"],
        ["🔄 Tab Switches", str(tab_switches), "🔴 High" if tab_switches > 0 else "🟢 None"],
        ["👥 Multiple Faces", str(multiple_faces), "🔴 High" if multiple_faces > 0 else "🟢 None"],
        ["👀 Looking Away", str(looking_away), "🟡 Medium" if looking_away > 0 else "🟢 None"],
        ["😨 Fear Expressions", str(fear_expressions), "🟡 Medium" if fear_expressions > 0 else "🟢 None"],
        ["🗣️ Speaking Detected", str(speaking), "🟡 Medium" if speaking > 0 else "🟢 None"],
        ["😠 Voice Anger", f"{voice_anger:.1f}%" if isinstance(voice_anger, float) else f"{voice_anger}", "🔴 High" if voice_anger > 50 else "🟡 Medium" if voice_anger > 20 else "🟢 None"],
    ]
    
    # Create table
    table = Table(violation_data, colWidths=[200, 80, 120])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (2, 0), colors.HexColor('#4f46e5')),
        ('TEXTCOLOR', (0, 0), (2, 0), colors.white),
        ('FONTNAME', (0, 0), (2, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (2, 0), 11),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'CENTER'),
        ('BACKGROUND', (0, 1), (2, -1), colors.HexColor('#f8fafc')),
        ('GRID', (0, 0), (2, -1), 0.5, colors.HexColor('#e2e8f0')),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (2, -1), 10),
        ('TOPPADDING', (0, 0), (2, -1), 8),
        ('BOTTOMPADDING', (0, 0), (2, -1), 8),
    ]))
    
    table.wrapOn(pdf, width - 100, 300)
    table.drawOn(pdf, 50, y - 130)
    
    y -= 170
    
    # ========== FOOTER SECTION ==========
    # Summary note
    if cheating_score > 70:
        summary = "⚠️ This candidate showed HIGH RISK behavior. Immediate review recommended."
        summary_color = colors.HexColor('#dc2626')
    elif cheating_score > 40:
        summary = "⚠️ This candidate showed MODERATE RISK. Further investigation suggested."
        summary_color = colors.HexColor('#d97706')
    else:
        summary = "✅ This candidate showed LOW RISK behavior. No immediate action required."
        summary_color = colors.HexColor('#16a34a')
    
    pdf.setFillColor(colors.HexColor('#f1f5f9'))
    pdf.rect(50, y - 30, width - 100, 40, fill=1, stroke=0)
    
    pdf.setFont("Helvetica-Bold", 10)
    pdf.setFillColor(summary_color)
    pdf.drawString(60, y - 15, summary)
    
    # Footer line
    pdf.setStrokeColor(colors.HexColor('#cbd5e1'))
    pdf.setLineWidth(1)
    pdf.line(50, 50, width - 50, 50)
    
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(colors.HexColor('#94a3b8'))
    pdf.drawString(50, 35, "This report is generated automatically by AI Proctoring System")
    pdf.drawString(50, 22, "© 2026 ProCert - All Rights Reserved")
    pdf.drawRightString(width - 50, 35, f"Page 1 of 1")
    
    pdf.save()
    buffer.seek(0)
    return buffer
def organization_reports(request):
    """Show all exam attempts (proctored + regular) for organization"""
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    org_id = request.session.get('user_id')
    org = Person.objects.get(id=org_id)
    
    # Get all candidates assigned to this organization
    assignments = Assignment.objects.filter(organization=org)
    candidate_ids = [a.candidate.id for a in assignments]
    
    # ========== PART 1: Get Proctoring Reports (with AI analysis) ==========
    proctoring_reports = ProctoringReport.objects.filter(
        candidate_id__in=candidate_ids
    ).order_by('-created_at')
    
    # ========== PART 2: Get Regular MCQ Attempts (old exams without proctoring) ==========
    regular_attempts = MCQAttempt.objects.filter(
        candidate_id__in=candidate_ids
    ).order_by('-submitted_at')
    
    # Combine both types into a single list
    all_attempts = []
    
    # Add proctoring reports
    for report in proctoring_reports:
        # Get violation counts from CheatingEvent model
        cheating_events = CheatingEvent.objects.filter(candidate=report.candidate)
        tab_switches = cheating_events.filter(event="Tab Switch").count()
        multiple_faces = cheating_events.filter(event="Multiple Faces").count()
        looking_away = cheating_events.filter(event="Looking Away").count()
        
        all_attempts.append({
            'type': 'proctored',
            'id': report.id,
            'candidate_name': report.candidate.username,
            'candidate_id': report.candidate.id,
            'test_name': report.test.title,
            'test_id': report.test.id,
            'attempt_date': report.created_at,
            'cheating_score': report.cheating_score,
            'score': None,
            'total_questions': None,
            'status': 'Completed with AI Proctoring',
            'has_pdf': True,
            'pdf_url': f'/organization/reports/download/{report.id}/',
            'tab_switches': tab_switches,
            'multiple_faces': multiple_faces,
            'looking_away': looking_away,
        })
    
    # Add regular MCQ attempts (old exams)
    for attempt in regular_attempts:
        # Check if this attempt already has a proctoring report
        has_proctoring = ProctoringReport.objects.filter(
            candidate=attempt.candidate, 
            test=attempt.test
        ).exists()
        
        if not has_proctoring:  # Only add if no proctoring report exists
            # Calculate percentage score
            total_questions = attempt.mcqanswer_set.count()
            score_percentage = (attempt.score / total_questions * 100) if total_questions > 0 else 0
            
            all_attempts.append({
                'type': 'regular',
                'id': attempt.id,
                'candidate_name': attempt.candidate.username,
                'candidate_id': attempt.candidate.id,
                'test_name': attempt.test.title,
                'test_id': attempt.test.id,
                'attempt_date': attempt.submitted_at,
                'cheating_score': None,
                'score': f"{attempt.score}/{total_questions}",
                'score_percentage': score_percentage,
                'total_questions': total_questions,
                'status': 'Completed (Standard Mode)',
                'has_pdf': False,
                'pdf_url': None,
                'tab_switches': 0,
                'multiple_faces': 0,
                'looking_away': 0,
            })
    
    # Sort by date (newest first)
    all_attempts.sort(key=lambda x: x['attempt_date'], reverse=True)
    
    # Calculate statistics
    total_attempts = len(all_attempts)
    proctored_count = len(proctoring_reports)
    regular_count = len([a for a in all_attempts if a['type'] == 'regular'])
    
    # Risk statistics (only for proctored exams)
    high_risk_count = sum(1 for a in all_attempts if a.get('cheating_score') and a['cheating_score'] > 70)
    medium_risk_count = sum(1 for a in all_attempts if a.get('cheating_score') and 31 <= a['cheating_score'] <= 70)
    low_risk_count = sum(1 for a in all_attempts if a.get('cheating_score') and a['cheating_score'] < 30)
    
    # Average cheating score (only for proctored exams)
    cheating_scores = [a['cheating_score'] for a in all_attempts if a.get('cheating_score') is not None]
    avg_cheating_score = sum(cheating_scores) / len(cheating_scores) if cheating_scores else 0
    
    context = {
        'all_attempts': all_attempts,
        'total_attempts': total_attempts,
        'proctored_count': proctored_count,
        'regular_count': regular_count,
        'avg_cheating_score': avg_cheating_score,
        'high_risk_count': high_risk_count,
        'medium_risk_count': medium_risk_count,
        'low_risk_count': low_risk_count,
    }
    
    return render(request, 'organization_reports.html', context)
def download_report(request, report_id):
    """Download a specific proctoring report PDF"""
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    report = get_object_or_404(ProctoringReport, id=report_id)
    
    # Check if this report belongs to organization's candidate
    org_id = request.session.get('user_id')
    org = Person.objects.get(id=org_id)
    is_assigned = Assignment.objects.filter(organization=org, candidate=report.candidate).exists()
    
    if not is_assigned:
        return redirect('login')
    
    return FileResponse(report.pdf_file, as_attachment=True, filename=report.pdf_file.name)
@csrf_exempt
def log_cheating_event(request):
    if request.method == "POST":
        user_id = request.session.get('user_id')
        if not user_id:
            return JsonResponse({"status": "failed", "error": "User not logged in"})
        
        candidate = Person.objects.get(id=user_id)
        data = json.loads(request.body)
        event = data.get("event")
        
        CheatingEvent.objects.create(
            candidate=candidate,
            event=event
        )
        
        return JsonResponse({"status": "saved"})
    
    return JsonResponse({"status": "invalid request"})

def org_cheating_alerts(request):
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    org_id = request.session.get('user_id')
    assignments = Assignment.objects.filter(organization_id=org_id)
    candidate_ids = [a.candidate.id for a in assignments]
    events = CheatingEvent.objects.filter(candidate_id__in=candidate_ids).order_by('-created_at')
    
    total_events = events.count()
    candidate_count = events.values('candidate').distinct().count()
    
    context = {
        "events": events,
        'total_events': total_events,
        'candidate_count': candidate_count,
    }
    
    return render(request, "org_alerts.html", context)  

def clear_cheating_events(request):
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    CheatingEvent.objects.all().delete()
    return redirect('org_alerts')

def video_call(request, room_name):
    if request.session.get('role') != 'organization':
        return redirect('login')
    
    return render(request, "video_call.html", {
        "room_name": room_name,
        "role": "organization"
    })

# ======================================================================================
#                    MODIFIED START TEST (with proctoring)
# ======================================================================================

def start_test(request, test_id):
    if request.session.get('role') != 'candidate':
        return redirect('login')
    
    candidate = Person.objects.get(id=request.session['user_id'])
    test = Test.objects.get(id=test_id)
    questions = MCQQuestion.objects.filter(test=test)
    
    test.status = True
    test.save()
    
    if MCQAttempt.objects.filter(candidate=candidate, test=test).exists():
        return render(request, "already_attempted.html", {"test": test})
    
    if request.method == "POST":
        attempt = MCQAttempt.objects.create(
            candidate=candidate,
            test=test,
        )
        
        score = 0
        for question in questions:
            selected = request.POST.get(f"question_{question.id}")
            is_correct = selected == question.correct_option
            if is_correct:
                score += 1
            
            MCQAnswer.objects.create(
                attempt=attempt,
                question=question,
                selected_option=selected,
                is_correct=is_correct
            )
        
        test.status = False
        test.current_candidate = None
        test.save()
        
        attempt.score = score
        attempt.save()
        
        return redirect('candidate_tests_list')
    
    return render(request, "start_test.html", {
        "test": test,
        "questions": questions,
        "room_name": str(test.id),
        'role': "candidate",
        'candidate_name': candidate.username,
    })
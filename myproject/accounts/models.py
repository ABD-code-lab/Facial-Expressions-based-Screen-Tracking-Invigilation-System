from django.db import models
from django.contrib.auth.hashers import make_password, check_password

class Person(models.Model):
    ROLE_CHOICES = (
        ('admin', 'Admin'),
        ('organization', 'Organization'),
        ('candidate', 'Candidate'),
    )
    username = models.CharField(max_length=150, unique=True)
    email = models.EmailField(unique=True)
    password = models.CharField(max_length=256)
    role = models.CharField(max_length=20, choices=ROLE_CHOICES)
    is_active = models.BooleanField(default=True)

    def set_password(self, raw_password):
        self.password = make_password(raw_password)
        self.save()

    def check_password(self, raw_password):
        return check_password(raw_password, self.password)

    def __str__(self):
        return f"{self.username} ({self.role})"

class Assignment(models.Model):
    organization = models.ForeignKey(
        Person,
        on_delete=models.CASCADE,
        limit_choices_to={'role': 'organization'},
        related_name='assigned_candidates'
    )
    candidate = models.ForeignKey(
        Person,
        on_delete=models.CASCADE,
        limit_choices_to={'role': 'candidate'},
        related_name='organization_assignment'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.candidate.username} → {self.organization.username}"

class OrganizationPayment(models.Model):
    PAYMENT_STATUS_CHOICES = (
        ('pending', 'Pending'),
        ('approved', 'Approved'),
        ('rejected', 'Rejected'),
    )
    
    RECORD_STATUS_CHOICES = (
        ('active', 'Active'),
        ('inactive', 'Inactive'),
    )
    
    org_name = models.CharField(max_length=20)  
    org_email = models.EmailField(blank=True)
    receipt = models.ImageField(upload_to='payment_receipts/')
    transaction_date = models.DateField(auto_now_add=True)
    created_at = models.DateTimeField(auto_now_add=True)

    payment_status = models.CharField(
        max_length=20,
        choices=PAYMENT_STATUS_CHOICES,
        default='pending'
    )
    
    record_status = models.CharField(
        max_length=20,
        choices=RECORD_STATUS_CHOICES,
        default='active'
    )

    def __str__(self):
        return self.org_name

class CandidateDetail (models.Model):
    org_n = models.CharField(max_length=50)
    can_n = models.CharField(max_length=25)
    can_e = models.EmailField()
    cur_t = models.DateField(auto_now_add=True)

    def __str__(self):
        return self.can_n

class Test(models.Model):
    organization = models.ForeignKey(Person, on_delete=models.CASCADE)
    title = models.CharField(max_length=100)
    duration = models.IntegerField(help_text="Duration in minutes")
    created_at = models.DateTimeField(auto_now_add=True)

    status = models.BooleanField(default=False)

    def __str__(self):
        return self.title


class MCQQuestion(models.Model):
    test = models.ForeignKey(Test, on_delete=models.CASCADE)

    question = models.TextField()

    option_a = models.CharField(max_length=200)
    option_b = models.CharField(max_length=200)
    option_c = models.CharField(max_length=200)
    option_d = models.CharField(max_length=200)

    correct_option = models.CharField(max_length=1)

    def __str__(self):
        return self.question


class MCQAttempt(models.Model):
    candidate = models.ForeignKey(Person, on_delete=models.CASCADE)
    test = models.ForeignKey(Test, on_delete=models.CASCADE)
    cheating_score = models.IntegerField(null=True, blank=True, default=0)
    score = models.IntegerField(default=0)
    submitted_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.candidate.username} - {self.test.title}"


class MCQAnswer(models.Model):
    attempt = models.ForeignKey(MCQAttempt, on_delete=models.CASCADE)
    question = models.ForeignKey(MCQQuestion, on_delete=models.CASCADE)
    
    selected_option = models.CharField(max_length=1)
    is_correct = models.BooleanField(default=False)

class CheatingEvent(models.Model):
    candidate = models.ForeignKey(Person, on_delete=models.CASCADE)
    event = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.candidate.username} - {self.event}"
class ProctoringReport(models.Model):
    candidate = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='proctoring_reports')
    test = models.ForeignKey(Test, on_delete=models.CASCADE)
    cheating_score = models.IntegerField()
    pdf_file = models.FileField(upload_to='proctoring_reports/', null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.candidate.username} - {self.test.title} - Score: {self.cheating_score}"
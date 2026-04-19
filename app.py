import os
import re
import io
import csv
import pickle
from flask import Flask, request, render_template, redirect, url_for, flash, make_response
from PyPDF2 import PdfReader
import spacy

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key-change-me')

# Configuration========================================================================================================
ALLOWED_EXTENSIONS = {'pdf', 'txt'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB limit per request
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Load models===========================================================================================================
MODEL_DIR = 'models'
rf_classifier_categorization = pickle.load(open(os.path.join(MODEL_DIR, 'rf_classifier_categorization.pkl'), 'rb'))
tfidf_vectorizer_categorization = pickle.load(open(os.path.join(MODEL_DIR, 'tfidf_vectorizer_categorization.pkl'), 'rb'))
rf_classifier_job_recommendation = pickle.load(open(os.path.join(MODEL_DIR, 'rf_classifier_job_recommendation.pkl'), 'rb'))
tfidf_vectorizer_job_recommendation = pickle.load(open(os.path.join(MODEL_DIR, 'tfidf_vectorizer_job_recommendation.pkl'), 'rb'))

# Initialize spaCy for advanced name extraction
nlp = spacy.load('en_core_web_sm')  # Ensure you have this model installed

# Helper Functions=====================================================================================================

def allowed_file(filename):
    """Check if the file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def clean_resume(text):
    """Clean the resume text by removing URLs, special characters, and extra spaces."""
    clean_text = re.sub(r'http\S+\s', ' ', text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+\s', ' ', clean_text)
    clean_text = re.sub(r'@\S+', '  ', clean_text)
    clean_text = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]', ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text)
    return clean_text

def predict_category(resume_text):
    """Predict the category of the resume."""
    resume_text = clean_resume(resume_text)
    resume_tfidf = tfidf_vectorizer_categorization.transform([resume_text])
    predicted_category = rf_classifier_categorization.predict(resume_tfidf)[0]
    return predicted_category

def job_recommendation(resume_text):
    """Recommend a job based on the resume content."""
    resume_text = clean_resume(resume_text)
    resume_tfidf = tfidf_vectorizer_job_recommendation.transform([resume_text])
    recommended_job = rf_classifier_job_recommendation.predict(resume_tfidf)[0]
    return recommended_job

def pdf_to_text(file):
    """Extract text from a PDF file."""
    reader = PdfReader(file)
    text = ''
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

# Resume Parsing Functions============================================================================================

def extract_contact_number_from_resume(text):
    """
    Extract the first valid phone number from the resume using regular expressions.
    """
    # Regex pattern for matching phone numbers (supports various formats)
    phone_pattern = r'''
        (?:(?:\+|00)(?:\d{1,3})[\s.-]?)?  # Optional country code
        (?:
            (?:\d{3}[\s.-]?\d{3}[\s.-]?\d{4})  # Format: XXX-XXX-XXXX
            |
            (?:\d{2}[\s.-]?\d{4}[\s.-]?\d{4})  # Format: XX-XXXX-XXXX
            |
            (?:\d{4}[\s.-]?\d{3}[\s.-]?\d{3})  # Format: XXXX-XXX-XXX
            |
            (?:\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4})  # Format: (XXX) XXX-XXXX
            |
            (?:\d{10,14})  # Simple string of 10-14 digits
        )
    '''

    # Find all phone numbers in the text
    phones = re.findall(phone_pattern, text, re.VERBOSE)

    # Process and return the first valid phone number found, or 'N/A' if none found
    if phones:
        # Remove any non-digit characters and return the first match
        return re.sub(r'\D', '', phones[0])

    return 'N/A'

def extract_email_from_resume(text):
    """
    Extract the first valid email address from the resume using regular expressions.
    """
    # Regex pattern for matching email addresses
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'

    # Find all email addresses in the text
    emails = re.findall(email_pattern, text)

    # Return the first valid email found, or 'N/A' if none found
    if emails:
        return emails[0]

    return 'N/A'

def extract_skills_from_resume(text):
    """Extract skills from resume text based on predefined skills list."""
    skills_list = [
        # [Expanded Skills List as provided earlier]
        'Python', 'Data Analysis', 'Machine Learning', 'Communication', 'Project Management', 'Deep Learning', 'SQL',
        'Tableau', 'Java', 'C++', 'JavaScript', 'HTML', 'CSS', 'React', 'Angular', 'Node.js', 'MongoDB', 'Express.js',
        'Git', 'Research', 'Statistics', 'Quantitative Analysis', 'Qualitative Analysis', 'SPSS', 'R',
        'Data Visualization', 'Matplotlib', 'Seaborn', 'Plotly', 'Pandas', 'Numpy', 'Scikit-learn', 'TensorFlow',
        'Keras', 'PyTorch', 'NLTK', 'Text Mining', 'Natural Language Processing', 'Computer Vision',
        'Image Processing', 'OCR', 'Speech Recognition', 'Recommendation Systems', 'Collaborative Filtering',
        'Content-Based Filtering', 'Reinforcement Learning', 'Neural Networks', 'Convolutional Neural Networks',
        'Recurrent Neural Networks', 'Generative Adversarial Networks', 'XGBoost', 'Random Forest', 'Decision Trees',
        'Support Vector Machines', 'Linear Regression', 'Logistic Regression', 'K-Means Clustering',
        'Hierarchical Clustering', 'DBSCAN', 'Association Rule Learning', 'Apache Hadoop', 'Apache Spark',
        'MapReduce', 'Hive', 'HBase', 'Apache Kafka', 'Data Warehousing', 'ETL', 'Big Data Analytics',
        'Cloud Computing', 'Amazon Web Services (AWS)', 'Microsoft Azure', 'Google Cloud Platform (GCP)',
        'Docker', 'Kubernetes', 'Linux', 'Shell Scripting', 'Cybersecurity', 'Network Security',
        'Penetration Testing', 'Firewalls', 'Encryption', 'Malware Analysis', 'Digital Forensics', 'CI/CD',
        'DevOps', 'Agile Methodology', 'Scrum', 'Kanban', 'Continuous Integration', 'Continuous Deployment',
        'Software Development', 'Web Development', 'Mobile Development', 'Backend Development', 'Frontend Development',
        'Full-Stack Development', 'UI/UX Design', 'Responsive Design', 'Wireframing', 'Prototyping', 'User Testing',
        'Adobe Creative Suite', 'Photoshop', 'Illustrator', 'InDesign', 'Figma', 'Sketch', 'Zeplin', 'InVision',
        'Product Management', 'Market Research', 'Customer Development', 'Lean Startup', 'Business Development',
        'Sales', 'Marketing', 'Content Marketing', 'Social Media Marketing', 'Email Marketing', 'SEO', 'SEM', 'PPC',
        'Google Analytics', 'Facebook Ads', 'LinkedIn Ads', 'Lead Generation', 'Customer Relationship Management (CRM)',
        'Salesforce', 'HubSpot', 'Zendesk', 'Intercom', 'Customer Support', 'Technical Support', 'Troubleshooting',
        'Ticketing Systems', 'ServiceNow', 'ITIL', 'Quality Assurance', 'Manual Testing', 'Automated Testing',
        'Selenium', 'JUnit', 'Load Testing', 'Performance Testing', 'Regression Testing', 'Black Box Testing',
        'White Box Testing', 'API Testing', 'Mobile Testing', 'Usability Testing', 'Accessibility Testing',
        'Cross-Browser Testing', 'Agile Testing', 'User Acceptance Testing', 'Software Documentation',
        'Technical Writing', 'Copywriting', 'Editing', 'Proofreading', 'Content Management Systems (CMS)',
        'WordPress', 'Joomla', 'Drupal', 'Magento', 'Shopify', 'E-commerce', 'Payment Gateways',
        'Inventory Management', 'Supply Chain Management', 'Logistics', 'Procurement', 'ERP Systems', 'SAP',
        'Oracle', 'Microsoft Dynamics', 'Power BI', 'QlikView', 'Looker', 'Data Engineering', 'Data Governance',
        'Data Quality', 'Master Data Management', 'Predictive Analytics', 'Prescriptive Analytics',
        'Descriptive Analytics', 'Business Intelligence', 'Dashboarding', 'Reporting', 'Data Mining', 'Web Scraping',
        'API Integration', 'RESTful APIs', 'GraphQL', 'SOAP', 'Microservices', 'Serverless Architecture',
        'Lambda Functions', 'Event-Driven Architecture', 'Message Queues', 'Socket.io', 'WebSockets', 'Ruby',
        'Ruby on Rails', 'PHP', 'Symfony', 'Laravel', 'CakePHP', 'Zend Framework', 'ASP.NET', 'C#', 'VB.NET',
        'ASP.NET MVC', 'Entity Framework', 'Spring', 'Hibernate', 'Struts', 'Kotlin', 'Swift', 'Objective-C',
        'iOS Development', 'Android Development', 'Flutter', 'React Native', 'Ionic', 'Material Design',
        'SwiftUI', 'RxJava', 'RxSwift', 'Django', 'Flask', 'FastAPI', 'Falcon', 'Tornado', 'GraphQL',
        'RESTful Web Services', 'SOAP', 'Microservices Architecture', 'Serverless Computing', 'AWS Lambda',
        'Google Cloud Functions', 'Azure Functions', 'Server Administration', 'System Administration',
        'Network Administration', 'Database Administration', 'MySQL', 'PostgreSQL', 'SQLite', 'Microsoft SQL Server',
        'Oracle Database', 'NoSQL', 'Cassandra', 'Redis', 'Elasticsearch', 'Firebase', 'Google Tag Manager',
        'Adobe Analytics', 'Marketing Automation', 'Customer Data Platforms', 'Segment', 'Salesforce Marketing Cloud',
        'HubSpot CRM', 'Zapier', 'IFTTT', 'Workflow Automation', 'Robotic Process Automation (RPA)', 'UI Automation',
        'Natural Language Generation (NLG)', 'Virtual Reality (VR)', 'Augmented Reality (AR)', 'Mixed Reality (MR)',
        'Unity', 'Unreal Engine', '3D Modeling', 'Animation', 'Motion Graphics', 'Game Design', 'Game Development',
        'Level Design', 'Unity3D', 'Unreal Engine 4', 'Blender', 'Maya', 'Adobe After Effects',
        'Adobe Premiere Pro', 'Final Cut Pro', 'Video Editing', 'Audio Editing', 'Sound Design',
        'Music Production', 'Conversion Rate Optimization (CRO)', 'A/B Testing', 'Customer Experience (CX)',
        'User Experience (UX)', 'User Interface (UI)', 'Persona Development', 'User Journey Mapping',
        'Information Architecture (IA)', 'Internationalization (I18n)', 'Localization (L10n)',
        'Voice User Interface (VUI)', 'Chatbots', 'Natural Language Understanding (NLU)',
        'Speech Synthesis', 'Emotion Detection', 'Sentiment Analysis', 'Image Recognition', 'Object Detection',
        'Facial Recognition', 'Gesture Recognition', 'Document Recognition', 'Fraud Detection',
        'Cyber Threat Intelligence', 'Security Information and Event Management (SIEM)',
        'Vulnerability Assessment', 'Incident Response', 'Forensic Analysis',
        'Security Operations Center (SOC)', 'Identity and Access Management (IAM)',
        'Single Sign-On (SSO)', 'Multi-Factor Authentication (MFA)', 'Blockchain',
        'Cryptocurrency', 'Decentralized Finance (DeFi)', 'Smart Contracts', 'Web3',
        'Non-Fungible Tokens (NFTs)', 'Agile Project Management', 'Business Analysis',
        'Change Management', 'Data Migration', 'Enterprise Architecture',
        'Financial Modeling', 'Game Theory', 'Geospatial Analysis', 'Human Resources (HR)',
        'Incident Management', 'IT Governance', 'Knowledge Management',
        'Lean Manufacturing', 'Market Analysis', 'Negotiation', 'Network Architecture',
        'Operations Management', 'Performance Metrics', 'Product Lifecycle Management',
        'Process Optimization', 'Risk Assessment', 'Scrum Master', 'Service Management',
        'Strategic Planning', 'Supply Chain Optimization', 'Technical Support',
        'User Training'
    ]

    skills = []

    for skill in skills_list:
        pattern = r"\b{}\b".format(re.escape(skill))
        if re.search(pattern, text, re.IGNORECASE):
            skills.append(skill)

    return skills if skills else ['N/A']

def extract_education_from_resume(text):
    """Extract education details from resume text based on predefined education keywords."""
    education_keywords = [
        # [Expanded Education Keywords as provided earlier]
        'Computer Science', 'Information Technology', 'Software Engineering', 'Electrical Engineering',
        'Mechanical Engineering', 'Civil Engineering', 'Chemical Engineering', 'Biomedical Engineering',
        'Aerospace Engineering', 'Nuclear Engineering', 'Industrial Engineering', 'Systems Engineering',
        'Environmental Engineering', 'Petroleum Engineering', 'Geological Engineering', 'Marine Engineering',
        'Robotics Engineering', 'Biotechnology', 'Biochemistry', 'Microbiology', 'Genetics', 'Molecular Biology',
        'Bioinformatics', 'Neuroscience', 'Biophysics', 'Biostatistics', 'Pharmacology', 'Physiology', 'Anatomy',
        'Pathology', 'Immunology', 'Epidemiology', 'Public Health', 'Health Administration', 'Nursing', 'Medicine',
        'Dentistry', 'Pharmacy', 'Veterinary Medicine', 'Medical Technology', 'Radiography',
        'Physical Therapy', 'Occupational Therapy', 'Speech Therapy', 'Nutrition', 'Sports Science',
        'Kinesiology', 'Exercise Physiology', 'Sports Medicine', 'Rehabilitation Science', 'Psychology',
        'Counseling', 'Social Work', 'Sociology', 'Anthropology', 'Criminal Justice', 'Political Science',
        'International Relations', 'Economics', 'Finance', 'Accounting', 'Business Administration', 'Management',
        'Marketing', 'Entrepreneurship', 'Hospitality Management', 'Tourism Management', 'Supply Chain Management',
        'Logistics Management', 'Operations Management', 'Human Resource Management',
        'Organizational Behavior', 'Project Management', 'Quality Management', 'Risk Management',
        'Strategic Management', 'Public Administration', 'Urban Planning', 'Architecture', 'Interior Design',
        'Landscape Architecture', 'Fine Arts', 'Visual Arts', 'Graphic Design', 'Fashion Design', 'Industrial Design',
        'Product Design', 'Animation', 'Film Studies', 'Media Studies', 'Communication Studies', 'Journalism',
        'Broadcasting', 'Creative Writing', 'English Literature', 'Linguistics', 'Translation Studies',
        'Foreign Languages', 'Modern Languages', 'Classical Studies', 'History', 'Archaeology', 'Philosophy',
        'Theology', 'Religious Studies', 'Ethics', 'Education', 'Early Childhood Education',
        'Elementary Education', 'Secondary Education', 'Special Education', 'Higher Education',
        'Adult Education', 'Distance Education', 'Online Education', 'Instructional Design', 'Curriculum Development',
        'Library Science', 'Information Science', 'Computer Engineering', 'Software Development', 'Cybersecurity',
        'Information Security', 'Network Engineering', 'Data Science', 'Data Analytics', 'Business Analytics',
        'Operations Research', 'Decision Sciences', 'Human-Computer Interaction', 'User Experience Design',
        'User Interface Design', 'Digital Marketing', 'Content Strategy', 'Brand Management',
        'Public Relations', 'Corporate Communications', 'Media Production', 'Digital Media', 'Web Development',
        'Mobile App Development', 'Game Development', 'Virtual Reality', 'Augmented Reality', 'Blockchain Technology',
        'Cryptocurrency', 'Digital Forensics', 'Forensic Science', 'Criminalistics', 'Crime Scene Investigation',
        'Emergency Management', 'Fire Science', 'Environmental Science', 'Climate Science', 'Meteorology',
        'Geography', 'Geomatics', 'Remote Sensing', 'Geoinformatics', 'Cartography', 'GIS (Geographic Information Systems)',
        'Environmental Management', 'Sustainability Studies', 'Renewable Energy', 'Green Technology', 'Ecology',
        'Conservation Biology', 'Wildlife Biology', 'Zoology', 'Agile Project Management', 'Business Analysis',
        'Change Management', 'Data Migration', 'Enterprise Architecture', 'Financial Modeling', 'Game Theory',
        'Geospatial Analysis', 'Human Resources (HR)', 'Incident Management', 'IT Governance', 'Knowledge Management',
        'Lean Manufacturing', 'Market Analysis', 'Negotiation', 'Network Architecture', 'Operations Management',
        'Performance Metrics', 'Product Lifecycle Management', 'Process Optimization', 'Risk Assessment',
        'Scrum Master', 'Service Management', 'Strategic Planning', 'Supply Chain Optimization', 'Technical Support',
        'User Training'
    ]

    education = []

    for keyword in education_keywords:
        pattern = r"(?i)\b{}\b".format(re.escape(keyword))
        if re.search(pattern, text):
            education.append(keyword)

    return education if education else ['N/A']


def extract_name_from_resume(text):
    """
    Extract the name from a resume using both heuristics and spaCy's Named Entity Recognition.
    This function prioritizes names found in the first few lines and validates them.
    """
    # Split the resume into lines and prioritize the first few lines (name usually appears early)
    lines = text.strip().split('\n')

    # Clean up lines by removing extra spaces and ensuring they are not empty
    lines = [line.strip() for line in lines if line.strip()]

    # Heuristic: Check first 5 lines for possible names
    possible_names = []
    for line in lines[:5]:
        # Use regex to capture capitalized word sequences (heuristic for names)
        matches = re.findall(r'\b[A-Z][a-z]*\b(?:\s\b[A-Z][a-z]*\b)+', line)
        possible_names.extend(matches)

    # Validate possible names with spaCy's NER
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == 'PERSON':
            possible_names.append(ent.text)

    # Return the first valid name (prioritizing lines from the top)
    for name in possible_names:
        if len(name.split()) >= 2:  # Simple validation: name must have at least 2 words
            return name

    return 'N/A'




# Routes==============================================================================================================

@app.route('/')
def resume():
    """Render the resume upload page."""
    return render_template("resume.html")

@app.route('/pred', methods=['POST'])
def pred():
    """Handle the resume upload and processing."""
    if 'resumes' not in request.files:
        flash('No file part in the request.')
        return redirect(url_for('resume'))

    files = request.files.getlist('resumes')

    if not files or files[0].filename == '':
        flash('No files selected.')
        return redirect(url_for('resume'))

    results = []
    for file in files:
        filename = file.filename

        if not allowed_file(filename):
            # Skip unsupported file formats
            results.append({
                'filename': filename,
                'name': 'N/A',
                'email': 'N/A',
                'phone': 'N/A',
                'predicted_category': 'Invalid file format',
                'recommended_job': 'N/A',
                'extracted_skills': ['N/A'],
                'extracted_education': ['N/A']
            })
            continue

        try:
            if filename.lower().endswith('.pdf'):
                text = pdf_to_text(file)
            elif filename.lower().endswith('.txt'):
                text = file.read().decode('utf-8')
            else:
                text = ''

            if not text.strip():
                # If no text extracted
                results.append({
                    'filename': filename,
                    'name': 'N/A',
                    'email': 'N/A',
                    'phone': 'N/A',
                    'predicted_category': 'No text found',
                    'recommended_job': 'N/A',
                    'extracted_skills': ['N/A'],
                    'extracted_education': ['N/A']
                })
                continue

            predicted_category = predict_category(text)
            recommended_job = job_recommendation(text)
            phone = extract_contact_number_from_resume(text)
            email = extract_email_from_resume(text)
            extracted_skills = extract_skills_from_resume(text)
            extracted_education = extract_education_from_resume(text)
            name = extract_name_from_resume(text)

            results.append({
                'filename': filename,
                'name': name,
                'email': email,
                'phone': phone,
                'predicted_category': predicted_category,
                'recommended_job': recommended_job,
                'extracted_skills': extracted_skills,
                'extracted_education': extracted_education
            })

        except Exception as e:
            # Handle any unexpected errors during processing
            results.append({
                'filename': filename,
                'name': 'Error',
                'email': 'Error',
                'phone': 'Error',
                'predicted_category': f'Error processing file: {str(e)}',
                'recommended_job': 'Error',
                'extracted_skills': ['Error'],
                'extracted_education': ['Error']
            })

    return render_template('resume.html', results=results)

@app.route('/download', methods=['POST'])
def download():
    """Allow users to download the results as a CSV file."""
    results = request.form.get('results')
    if not results:
        flash('No results to download.')
        return redirect(url_for('resume'))

    # Convert results to CSV
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['Filename', 'Name', 'Email', 'Phone', 'Category', 'Recommended Job', 'Skills', 'Education'])
    for result in results:
        cw.writerow([
            result['filename'],
            result['name'],
            result['email'],
            result['phone'],
            result['predicted_category'],
            result['recommended_job'],
            '; '.join(result['extracted_skills']),
            '; '.join(result['extracted_education'])
        ])
    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = "attachment; filename=results.csv"
    output.headers["Content-type"] = "text/csv"
    return output

# Error Handlers========================================================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    flash('File Too Large. Maximum file size is 16MB.')
    return redirect(url_for('resume'))

@app.errorhandler(404)
def page_not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(error):
    return render_template('500.html'), 500

# Main===============================================================================================================

if __name__ == '__main__':
    app.run(debug=True)

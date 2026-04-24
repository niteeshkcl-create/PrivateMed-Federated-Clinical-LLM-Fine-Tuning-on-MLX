import json # For writing data in JSON format
import random # For random selection of clinical components
import os # For managing directory paths

# List of high-fidelity clinical diagnoses
DIAGNOSES = [
    "Acute Myocardial Infarction", 
    "Chronic Kidney Disease, Stage 3", 
    "Type 2 Diabetes Mellitus with Neuropathy", 
    "Community-Acquired Pneumonia", 
    "Atrial Fibrillation, Paroxysmal"
]

# Standard medications associated with the diagnoses above
MEDICATIONS = ["Metformin", "Lisinopril", "Atorvastatin", "Amlodipine", "Metoprolol"]

# Realistic clinical symptoms reported by patients
SYMPTOMS = [
    "substernal chest pain radiating to the left arm",
    "shortness of breath on exertion",
    "bilateral lower extremity edema",
    "productive cough with yellow sputum",
    "palpitations and lightheadedness",
    "increased thirst and frequent urination",
    "burning sensation in the feet"
]

# Patient history snippets to make the notes look authentic
HISTORY = [
    "The patient is a 65-year-old male with a history of hypertension and hyperlipidemia.",
    "A 72-year-old female presents with acute onset of symptoms.",
    "Patient has a long-standing history of tobacco use (30 pack-years).",
    "Medical history is significant for coronary artery disease s/p stent placement in 2018."
]

# Physical exam findings to simulate doctor's observations
PHYSICAL_EXAM = [
    "Vitals: BP 145/90, HR 88, Temp 98.6. Cardiovascular: RRR, no murmurs.",
    "Lungs: Decreased breath sounds at the right base with crackles.",
    "Extremities: 2+ pitting edema to the mid-calf.",
    "Neurological: Decreased sensation to light touch in a stocking-glove distribution."
]

# Templates used to assemble a full clinical note
TEMPLATES = [
    "{history} {symptom}. {exam} Assessment: {diag}. Plan: Start {med}.",
    "Admission Note: {history} Presenting with {symptom}. Physical exam reveals {exam}. Diagnosis: {diag}. Medications: {med}.",
    "Discharge Summary: {diag} managed during stay. {history} Currently stable on {med}.",
    "Progress Note: {diag} management ongoing. {exam} Patient reports improvement in {symptom}. Continue {med}."
]

def generate_synthetic_ehr(num_samples=100, output_file="clinical_data.jsonl"):
    """
    Generates a set of synthetic EHR notes and saves them to a JSONL file.
    """
    data = [] # List to store generated notes
    for _ in range(num_samples):
        # Randomly sample components for the note
        diag = random.choice(DIAGNOSES)
        med = random.choice(MEDICATIONS)
        symptom = random.choice(SYMPTOMS)
        history = random.choice(HISTORY)
        exam = random.choice(PHYSICAL_EXAM)
        
        # Assemble the note using a random template
        text = random.choice(TEMPLATES).format(
            history=history, 
            symptom=symptom, 
            exam=exam, 
            diag=diag, 
            med=med
        )
        data.append({"text": text, "label": diag}) # Store text and the target label
    
    # Write the assembled notes to the output file
    with open(output_file, 'w') as f:
        for entry in data:
            f.write(json.dumps(entry) + '\n') # Write each note as a single JSON line
    print(f"Generated {num_samples} samples in {output_file}")

if __name__ == "__main__":
    # Create the data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    # Generate 50 samples for each of the 5 simulated hospital clients
    for i in range(5):
        generate_synthetic_ehr(50, f"data/hospital_{i}.jsonl")

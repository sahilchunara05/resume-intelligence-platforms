import os
import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class EducationDetail(BaseModel):
    degree_type: str = Field(description="Type of degree: diploma, bachelor, master, or unknown")
    is_it_candidate: int = Field(description="1 if IT/Computer Science related degree, else 0")
    score: float = Field(description="CGPA/GPA converted to 10-point scale. If not found, use 0.0")

class ProjectDetail(BaseModel):
    name: str = Field(description="Name of the project")
    duration: str = Field(description="Duration or date of the project. Leave empty if not found.")
    description: str = Field(description="Detailed description of the project and technologies used")

class CandidateIdentity(BaseModel):
    name: Optional[str] = Field(description="Full name")
    email: Optional[str] = Field(description="Email address")
    phone: Optional[str] = Field(description="Phone number")
    location: Optional[str] = Field(description="Location (City, Country)")

class ResumeData(BaseModel):
    identity: CandidateIdentity
    skills: List[str] = Field(description="Comprehensive list of ALL individual technical skills, programming languages, databases, cloud platforms, hardware, and tools mentioned in the resume. Extract every single one separately, do not group them.")
    experience: List[str] = Field(description="List of raw strings representing work experience, internships, etc. Include role, company, and description in one string per role.")
    projects: List[ProjectDetail] = Field(description="List of parsed projects")
    education: List[EducationDetail] = Field(description="List of parsed education details")
    achievements: List[str] = Field(description="List of achievements and certifications")
    languages: List[str] = Field(description="List of spoken languages")
    interests: List[str] = Field(description="List of hobbies and interests")
    summary: List[str] = Field(description="Summary or objective statement lines")
    jd_match_score: Optional[int] = Field(default=None, description="Score from 0 to 100 indicating how well the candidate matches the Job Description, if provided.")
    jd_match_reasoning: Optional[str] = Field(default=None, description="A 1-2 sentence explanation for the jd_match_score.")

class LLMParser:
    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY not found. LLM extraction will fail.")
            self.client = None
        else:
            self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.5-flash"

    def extract_structured_data(self, markdown_text: str, jd_text: Optional[str] = None) -> Dict[str, Any]:
        if not self.client:
            raise ValueError("GEMINI_API_KEY is missing. Cannot perform LLM extraction.")

        jd_instruction = ""
        if jd_text:
            jd_instruction = f"\n        7. Job Match: Compare the candidate's profile against this Job Description:\n        {jd_text}\n        Provide a 'jd_match_score' (0-100) and 'jd_match_reasoning'."

        prompt = f"""
        You are an expert ATS parser. Carefully read the resume markdown and extract the following candidate data precisely:
        1. Candidate identity: Extract full name, email, phone, and location.
        2. Skills: Extract a flat list of all technical skills, programming languages, tools, and frameworks.
        3. Experience: Extract all work experience and internships. For each role, provide a single string combining the company name, role title, duration, and a detailed description of their responsibilities. If there is no experience, leave the list empty.
        4. Projects: Extract all projects. Identify the actual project name (do NOT use section headers like 'Tools' or 'Tech Stack' as a project name). Extract the duration, and a detailed description including the technologies used.
        5. Education: Extract all education details. Determine degree_type (diploma/bachelor/master/unknown). Set is_it_candidate=1 if it is an IT/Computer Science degree, otherwise 0. Extract the score/CGPA as a value out of 10.
        6. Other: Extract achievements, spoken languages, interests/hobbies, and the professional summary lines.{jd_instruction}

        Ensure NO data is lost. Do not hallucinate data.
        
        Resume Markdown:
        ---
        {markdown_text}
        ---
        """

        try:
            logger.info("Calling Gemini API for structured extraction...")
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ResumeData,
                    temperature=0.1,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            logger.exception("Failed to extract data using LLM")
            raise

def get_markdown_from_pdf(file_path: str | Path) -> str:
    import fitz
    doc = fitz.open(str(file_path))
    md_text = ""
    for page in doc:
        try:
            md_text += page.get_text("markdown") + "\n\n"
        except Exception:
            md_text += page.get_text("text") + "\n\n"
    doc.close()
    return md_text

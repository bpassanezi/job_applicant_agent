#!/usr/bin/env python
import sys
import warnings
import yaml

from datetime import datetime
import os

from job_applications.crew import JobApplications

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

# This main file is intended to be a way for you to run your
# crew locally, so refrain from adding unnecessary logic into this file.
# Replace with inputs you want to test with, it will automatically
# interpolate any tasks and agents information


def _clean_latex_output(raw_output_filepath, clean_output_filepath):
    # Clean up logic
    with open(raw_output_filepath, "r") as f:
        content = f.read()

    clean_content = (
        content.replace("```latex", "").replace("```", "").replace("**", "").strip()
    )

    with open(clean_output_filepath, "w") as f:
        f.write(clean_content)


def load_config():
    # Adjust path if your config.yaml is in a subfolder
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def run():
    """
    Run the crew.
    """
    config = load_config()
    paths = config["paths"]

    # Use paths from YAML
    with open(paths["resume_input"], "r") as f:
        resume_content = f.read()

    with open(paths["about_me_input"], "r") as f:
        about_me_content = f.read()

    with open(paths["cover_letter_input"], "r") as f:
        cover_letter_content = f.read()

    inputs = {
        "job_url": config["settings"]["job_url"],
        "resume_content": resume_content,
        "about_me_content": about_me_content,
        "cover_letter_content": cover_letter_content
    }

    try:
        job_application_crew = JobApplications(paths=config["paths"])
        job_application_crew.crew().kickoff(inputs=inputs)


        # Define output paths dynamically
        raw_resume_filepath = os.path.join(
            paths["output_resume_dir"], f"{paths['output_file_name']}"
        )
        clean_resume_filepath = os.path.join(
            paths["output_resume_dir"], f"{paths['output_clean_file_name']}"
        )

        raw_cover_letter_filepath = os.path.join(
            paths["output_resume_dir"], f"{paths['cover_letter_file_name']}"
        )
        clean_cover_letter_filepath = os.path.join(
            paths["output_resume_dir"], f"{paths['cover_letter_clean_file_name']}"
        )


        _clean_latex_output(raw_resume_filepath, clean_resume_filepath)
        _clean_latex_output(raw_cover_letter_filepath, clean_cover_letter_filepath)

        # Run pdflatex (using -output-directory keeps your root clean)
        os.system(
            f"pdflatex -output-directory={paths['output_resume_dir']} {clean_resume_filepath}"
        )

        os.system(
            f"pdflatex -output-directory={paths['output_resume_dir']} {clean_cover_letter_filepath}"
        )

    except Exception as e:
        raise Exception(f"An error occurred while running the crew: {e}")


def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {"topic": "AI LLMs", "current_year": str(datetime.now().year)}
    try:
        JobApplications().crew().train(
            n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs
        )

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")


def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        JobApplications().crew().replay(task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")


def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {"topic": "AI LLMs", "current_year": str(datetime.now().year)}

    try:
        JobApplications().crew().test(
            n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs
        )

    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Dict

# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators

from crewai_tools import ScrapeWebsiteTool, FileReadTool
from crewai import LLM
from crewai.tools import tool
import os

# 2. Initialize the Tool
# This tool allows the agent to scrape the text content of a website
scrape_tool = ScrapeWebsiteTool()


@CrewBase
class JobApplications:
    """JobApplications crew"""

    agents: List[BaseAgent]
    tasks: List[Task]
    paths: Dict

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools

    def __init__(self, paths: Dict = {}):
        self.paths = paths

        if self.paths:
            os.makedirs(self.paths["output_report_dir"], exist_ok=True)
            os.makedirs(self.paths["output_resume_dir"], exist_ok=True)
            print(f"Directories verified: {self.paths['output_report_dir']}")

    @agent
    def job_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["job_analyst"],  # type: ignore[index]
            tools=[scrape_tool],
            verbose=True,
        )

    @agent
    def career_coach_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config["career_coach_specialist"],  # type: ignore[index]
            # tools=[read_file_wrapper],
            verbose=True,
        )

    @agent
    def latex_specialist(self) -> Agent:
        return Agent(
            config=self.agents_config["latex_specialist"],  # type: ignore[index]
            # tools=[read_file_wrapper],
            verbose=True,
        )

    # To learn more about structured task outputs,
    # task dependencies, and task callbacks, check out the documentation:
    # https://docs.crewai.com/concepts/tasks#overview-of-a-task

    # @task
    # def extract_website_content_task(self) -> Task:
    #     return Task(
    #         config=self.tasks_config["extract_website_content_task"],  # type: ignore[index]
    #     )

    @task
    def job_analysis_task(self) -> Task:
        output_file_path = os.path.join(
            self.paths["output_report_dir"], self.paths["output_report_keywords_name"]
        )

        return Task(
            config=self.tasks_config["job_analysis_task"],  # type: ignore[index]
            # context=[self.extract_website_content_task()],
            output_file=output_file_path,
        )

    @task
    def resume_match_task(self) -> Task:
        output_file_path = os.path.join(
            self.paths["output_report_dir"], self.paths["output_report_match_name"]
        )

        return Task(
            config=self.tasks_config["resume_match_task"],  # type: ignore[index]
            context=[self.job_analysis_task()],
            output_file=output_file_path,
        )
    
    @task
    def create_cover_letter_task(self) -> Task:
        output_file_path = os.path.join(
            self.paths["output_report_dir"], "cover_letter.txt"
        )
        return Task(
            config=self.tasks_config["create_cover_letter_task"],  # type: ignore[index]
            context=[self.job_analysis_task(), self.resume_match_task()],
            output_file=output_file_path,
        )
    
    @task
    def resume_edit_task(self) -> Task:
        output_file_path = os.path.join(
            self.paths["output_resume_dir"], self.paths["output_file_name"]
        )

        return Task(
            config=self.tasks_config["resume_edit_task"],  # type: ignore[index]
            context=[self.resume_match_task()],
            output_file=output_file_path,
        )
    
    @task
    def cover_letter_edit_task(self) -> Task:
        output_file_path = os.path.join(
            self.paths["output_resume_dir"], "new_cover_letter.tex"
        )

        return Task(
            config=self.tasks_config["cover_letter_edit_task"],  # type: ignore[index]
            context=[self.create_cover_letter_task()],
            output_file=output_file_path,
        )

    @crew
    def crew(self) -> Crew:
        """Creates the JobApplications crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents,  # Automatically created by the @agent decorator
            tasks=self.tasks,  # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
        )

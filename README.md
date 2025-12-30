# Multi-Agent AI System

A powerful multi-agent framework that combines three specialized AI agents to plan, validate, and generate Python code from natural language requests.

![Multi-Agent System](public/main.jpg)

## Overview

This system orchestrates three AI agents working in sequence to transform your ideas into working Python code:

- **CrewAI** → Creates detailed technical implementation plans
- **Agno** → Validates plans using web search and verifies libraries/APIs
- **LangChain** → Generates the final Python code

All orchestrated seamlessly using **LangGraph** and powered by **Google Gemini**.

## Features

- 🤖 **Multi-Agent Workflow**: Three specialized agents working together
- 🔍 **Web Validation**: Automatic verification of libraries and APIs using DuckDuckGo search
- 💻 **Code Generation**: Produces ready-to-run Python code
- 🎨 **Streamlit UI**: Beautiful web interface for easy interaction
- ⚡ **Fast & Efficient**: Built on modern AI frameworks

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up your API key:**
   Create a `.env` file with:
   ```
   GOOGLE_API_KEY=your_api_key_here
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run streamlit_app.py
   ```

4. **Or run directly:**
   ```bash
   python Multi_agent.py
   ```

## How It Works

1. **Planning Phase**: CrewAI analyzes your request and creates a step-by-step technical plan
2. **Validation Phase**: Agno searches the web to verify libraries, APIs, and technical approaches
3. **Code Generation**: LangChain generates the complete Python code based on the validated plan

## Tech Stack

- **LangGraph** - Workflow orchestration
- **CrewAI** - Planning agent
- **Agno v2.0** - Research & validation agent
- **LangChain** - Code generation
- **Streamlit** - Web interface
- **Google Gemini** - LLM backend

## Example

Simply describe what you want:

> "Create a Python script to fetch data from an API using the requests library"

The system will:
- Plan the implementation
- Validate the approach
- Generate working code

---

Built with ❤️ using modern AI agent frameworks


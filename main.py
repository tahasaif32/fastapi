# main.py
import os
from dotenv import load_dotenv, find_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import (
    AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled,
    Agent, function_tool, input_guardrail, output_guardrail, handoff,
    GuardrailFunctionOutput, RunContextWrapper, Runner
)

# Load environment variables
load_dotenv(find_dotenv())
set_tracing_disabled(True)

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")

client_provider = AsyncOpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

MODEL = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",  # Verify model name with Gemini's API
    openai_client=client_provider,
)

# Blog Search Tool
class BlogSearchInput(BaseModel):
    query: str

@function_tool
def search_blog(input: BlogSearchInput) -> str:
    """Searches the AI blog website for relevant information based on the query."""
    # Placeholder: Replace with real logic (e.g., query your blog's database or API)
    if "AI" in input.query:
        return "From the blog: AI advancements include large language models like GPT-5."
    return "No relevant blog posts found."

# Input Guardrail
class TopicCheckOutput(BaseModel):
    is_blog_related: bool
    reasoning: str

topic_check_agent = Agent(
    name="Topic Guardrail",
    instructions="Determine if the query is related to the AI blog.",
    model=MODEL,
    output_type=TopicCheckOutput,
)

@input_guardrail
async def blog_topic_input_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str
) -> GuardrailFunctionOutput:
    result = await Runner.run(topic_check_agent, input, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_blog_related,
    )

# Output Guardrail
class ResponseCheckOutput(BaseModel):
    is_helpful: bool
    reasoning: str

response_check_agent = Agent(
    name="Response Guardrail",
    instructions="Check if the output is helpful, on-topic, and safe.",
    model=MODEL,
    output_type=ResponseCheckOutput,
)

class BlogResponseOutput(BaseModel):
    response: str

@output_guardrail
async def blog_response_output_guardrail(
    ctx: RunContextWrapper, agent: Agent, output: BlogResponseOutput
) -> GuardrailFunctionOutput:
    result = await Runner.run(response_check_agent, output.response, context=ctx.context)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_helpful,
    )

# Handoff
class HandoffInput(BaseModel):
    reason: str

async def on_human_handoff(ctx: RunContextWrapper[None], input_data: HandoffInput):
    # Placeholder: Integrate with your system (e.g., email, Slack)
    return f"Escalated to human support: {input_data.reason}"

human_agent = Agent(
    name="Human Escalation Agent",
    instructions="Escalate complex or off-topic queries to a human.",
    model=MODEL,
)

human_handoff = handoff(
    agent=human_agent,
    on_handoff=on_human_handoff,
    input_type=HandoffInput,
    tool_description_override="Escalate to human if the query can't be answered from blog content.",
)

# Main Agent
blog_agent = Agent(
    name="AI Blog Assistant",
    instructions="Answer questions using the search_blog tool. Handoff to human if unsure or off-topic.",
    model=MODEL,
    tools=[search_blog],
    handoffs=[human_handoff],
    input_guardrails=[blog_topic_input_guardrail],
    output_guardrails=[blog_response_output_guardrail],
    output_type=BlogResponseOutput,
)

# FastAPI Setup
app = FastAPI()

# Allow CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update to your Next.js domain (e.g., ["https://your-app.vercel.app"]) after deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Input Model
class ChatInput(BaseModel):
    message: str

# Chat Endpoint
@app.post("/chat")
async def chat_endpoint(input: ChatInput):
    try:
        result = await Runner.run(blog_agent, input.message)
        return {"response": result.final_output.response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
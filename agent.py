"""
Financial Markets Research Agent — LangGraph ReAct Agent with Tool Use

This agent can research Indian financial markets using three tools:
1. stock_data_fetcher - Fetch real-time stock data from yfinance (NSE/BSE)
2. market_news_search - Search financial news via Tavily Search
3. financial_calculator - Perform financial calculations

Built with: LangGraph, LangChain, OpenAI (gpt-4o-mini), Tavily Search, LangFuse observability

Author: Devjothi Dutta
Course: ISI Applied Agentic AI - Module 10 (AgenticOps)
Date: April 2026
"""

import os
import logging
from typing import Optional, Dict, Any
from datetime import datetime

import yfinance as yf
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langfuse.langchain import CallbackHandler

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


# ============================================================================
# TOOL 1: Stock Data Fetcher (yfinance)
# ============================================================================


@tool
def stock_data_fetcher(ticker: str) -> str:
    """
    Fetch real-time stock data for Indian stocks from Yahoo Finance.

    Args:
        ticker: Stock ticker symbol (e.g., 'RELIANCE.NS', 'TCS.NS', 'INFY.NS')
                NSE stocks use '.NS' suffix, BSE stocks use '.BO' suffix

    Returns:
        Formatted string with stock price, market cap, PE ratio, 52-week range, etc.
        Or error message if ticker is invalid or data unavailable.

    Example:
        >>> stock_data_fetcher("RELIANCE.NS")
        "Reliance Industries Ltd (RELIANCE.NS)\\nCurrent Price: ₹2,456.30\\n..."
    """
    # Input validation
    if not ticker or not isinstance(ticker, str):
        error_msg = "Invalid ticker: must be a non-empty string"
        logger.error(f"stock_data_fetcher validation error: {error_msg}")
        raise ValueError(error_msg)

    ticker = ticker.strip().upper()

    try:
        logger.info(f"Fetching stock data for ticker: {ticker}")

        # Fetch stock data from yfinance
        stock = yf.Ticker(ticker)
        info = stock.info

        # Verify data is available (yfinance returns empty dict for invalid tickers)
        if not info or "currentPrice" not in info:
            error_msg = f"No data available for ticker '{ticker}'. Check if ticker symbol is correct (use .NS for NSE, .BO for BSE)."
            logger.warning(error_msg)
            return error_msg

        # Extract key metrics
        company_name = info.get("longName", ticker)
        current_price = info.get("currentPrice", info.get("regularMarketPrice", "N/A"))
        market_cap = info.get("marketCap", "N/A")
        pe_ratio = info.get("trailingPE", "N/A")
        fifty_two_week_high = info.get("fiftyTwoWeekHigh", "N/A")
        fifty_two_week_low = info.get("fiftyTwoWeekLow", "N/A")
        volume = info.get("volume", "N/A")
        avg_volume = info.get("averageVolume", "N/A")

        # Format market cap in crores/billions
        if isinstance(market_cap, (int, float)):
            market_cap_cr = market_cap / 10000000  # Convert to crores
            market_cap_str = f"₹{market_cap_cr:,.0f} Cr"
        else:
            market_cap_str = str(market_cap)

        # Format volume
        if isinstance(volume, (int, float)):
            volume_str = f"{volume:,}"
        else:
            volume_str = str(volume)

        if isinstance(avg_volume, (int, float)):
            avg_volume_str = f"{avg_volume:,}"
        else:
            avg_volume_str = str(avg_volume)

        # Build response
        result = f"""
{company_name} ({ticker})
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Current Price: ₹{current_price}
Market Cap: {market_cap_str}
P/E Ratio: {pe_ratio}
52-Week High: ₹{fifty_two_week_high}
52-Week Low: ₹{fifty_two_week_low}
Volume (Today): {volume_str}
Avg Volume: {avg_volume_str}
Data Source: Yahoo Finance
Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
""".strip()

        logger.info(f"Successfully fetched data for {ticker}")
        return result

    except Exception as e:
        error_msg = f"Error fetching stock data for '{ticker}': {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"ERROR: {error_msg}"


# ============================================================================
# TOOL 2: Market News Search (Tavily)
# ============================================================================


# Module-level Tavily client — instantiated once, reused across tool calls.
# Reads TAVILY_API_KEY from environment automatically.
_tavily_search = TavilySearch(
    max_results=5,
    topic="news",
    search_depth="basic",
    time_range="week",
    include_answer=False,
)


@tool
def market_news_search(query: str) -> str:
    """
    Search for financial news and market updates using Tavily Search.

    Args:
        query: Search query (e.g., 'Reliance Industries latest news', 'Indian IT sector outlook')

    Returns:
        Formatted string with top 5 news results including title, snippet, and source.
        Or error message if search fails.

    Example:
        >>> market_news_search("TCS Q4 results 2024")
        "Top 5 news results for 'TCS Q4 results 2024':\\n1. TCS reports..."
    """
    # Input validation
    if not query or not isinstance(query, str):
        error_msg = "Invalid query: must be a non-empty string"
        logger.error(f"market_news_search validation error: {error_msg}")
        raise ValueError(error_msg)

    query = query.strip()

    if len(query) < 3:
        error_msg = "Query too short: must be at least 3 characters"
        logger.error(f"market_news_search validation error: {error_msg}")
        raise ValueError(error_msg)

    try:
        logger.info(f"Searching news for query: {query}")

        response = _tavily_search.invoke({"query": query})

        # Tavily returns a dict with 'results' key (list of {title, content, url, ...})
        results = response.get("results", []) if isinstance(response, dict) else []

        if not results:
            msg = f"No news results found for query: '{query}'"
            logger.warning(msg)
            return msg

        formatted_results = [f"Top {len(results)} news results for '{query}':\n"]

        for i, result in enumerate(results, 1):
            title = result.get("title", "No title")
            body = (result.get("content") or "No description").strip()
            link = result.get("url", "No link")

            # Truncate body to 200 chars
            if len(body) > 200:
                body = body[:197] + "..."

            formatted_results.append(f"{i}. {title}")
            formatted_results.append(f"   {body}")
            formatted_results.append(f"   Source: {link}\n")

        result_str = "\n".join(formatted_results)

        logger.info(f"Successfully retrieved {len(results)} news results for '{query}'")
        return result_str

    except Exception as e:
        error_msg = f"Error searching news for '{query}': {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"News search failed: {str(e)}"


# ============================================================================
# TOOL 3: Financial Calculator
# ============================================================================


@tool
def financial_calculator(calculation: str) -> str:
    """
    Perform financial calculations like percentage returns, PE comparisons, etc.

    Supported operations:
    - return: Calculate percentage return between two prices
      Format: "return from 100 to 150" → 50.0%
    - compare_pe: Compare PE ratios of two stocks
      Format: "compare_pe 25.5 and 18.3" → Stock 2 is cheaper (28% lower PE)
    - avg: Calculate average of numbers
      Format: "avg 10, 20, 30" → 20.0

    Args:
        calculation: Calculation request in natural language

    Returns:
        Formatted calculation result or error message.

    Example:
        >>> financial_calculator("return from 2000 to 2500")
        "Percentage Return: +25.0%"
    """
    # Input validation
    if not calculation or not isinstance(calculation, str):
        error_msg = "Invalid calculation: must be a non-empty string"
        logger.error(f"financial_calculator validation error: {error_msg}")
        raise ValueError(error_msg)

    calculation = calculation.strip().lower()

    try:
        logger.info(f"Processing calculation: {calculation}")

        # Parse calculation type and execute

        # RETURN calculation
        if "return" in calculation and "from" in calculation and "to" in calculation:
            parts = (
                calculation.replace("return", "")
                .replace("from", "")
                .replace("to", " ")
                .split()
            )
            numbers = [
                float(x.replace(",", ""))
                for x in parts
                if x.replace(".", "").replace(",", "").isdigit()
            ]

            if len(numbers) < 2:
                return "ERROR: Need two prices for return calculation (e.g., 'return from 100 to 150')"

            initial_price = numbers[0]
            final_price = numbers[1]

            if initial_price <= 0:
                return "ERROR: Initial price must be positive"

            pct_return = ((final_price - initial_price) / initial_price) * 100

            result = f"Percentage Return: {pct_return:+.2f}%\n"
            result += f"Initial Price: ₹{initial_price:,.2f}\n"
            result += f"Final Price: ₹{final_price:,.2f}\n"
            result += f"Absolute Change: ₹{final_price - initial_price:+,.2f}"

            logger.info(f"Return calculation successful: {pct_return:.2f}%")
            return result

        # COMPARE PE calculation
        elif "compare_pe" in calculation or "compare pe" in calculation:
            parts = (
                calculation.replace("compare_pe", "")
                .replace("compare pe", "")
                .replace("and", " ")
                .split()
            )
            numbers = [
                float(x.replace(",", ""))
                for x in parts
                if x.replace(".", "").replace(",", "").isdigit()
            ]

            if len(numbers) < 2:
                return "ERROR: Need two PE ratios for comparison (e.g., 'compare_pe 25.5 and 18.3')"

            pe1 = numbers[0]
            pe2 = numbers[1]

            if pe1 <= 0 or pe2 <= 0:
                return "ERROR: PE ratios must be positive"

            diff_pct = ((pe1 - pe2) / pe2) * 100

            if pe1 < pe2:
                cheaper = "Stock 1"
                cheaper_pe = pe1
                expensive_pe = pe2
            else:
                cheaper = "Stock 2"
                cheaper_pe = pe2
                expensive_pe = pe1

            result = f"PE Ratio Comparison:\n"
            result += f"Stock 1 PE: {pe1:.2f}\n"
            result += f"Stock 2 PE: {pe2:.2f}\n"
            result += f"{cheaper} is cheaper (PE {abs(diff_pct):.1f}% lower)\n"
            result += f"Premium: {abs(diff_pct):.1f}%"

            logger.info(f"PE comparison successful: {cheaper} is cheaper")
            return result

        # AVERAGE calculation
        elif "avg" in calculation or "average" in calculation:
            parts = (
                calculation.replace("avg", "")
                .replace("average", "")
                .replace(",", " ")
                .split()
            )
            numbers = [
                float(x.replace(",", ""))
                for x in parts
                if x.replace(".", "").replace(",", "").isdigit()
            ]

            if len(numbers) < 2:
                return "ERROR: Need at least two numbers for average (e.g., 'avg 10, 20, 30')"

            avg = sum(numbers) / len(numbers)

            result = f"Average: {avg:,.2f}\n"
            result += f"Values: {', '.join(f'{n:,.2f}' for n in numbers)}\n"
            result += f"Count: {len(numbers)}"

            logger.info(f"Average calculation successful: {avg:.2f}")
            return result

        else:
            return (
                "ERROR: Unsupported calculation type. Supported operations:\n"
                "1. return from X to Y - Calculate percentage return\n"
                "2. compare_pe X and Y - Compare two PE ratios\n"
                "3. avg X, Y, Z - Calculate average of numbers"
            )

    except ValueError as e:
        error_msg = f"Invalid number format in calculation '{calculation}': {str(e)}"
        logger.error(error_msg)
        return f"ERROR: {error_msg}"
    except Exception as e:
        error_msg = f"Error processing calculation '{calculation}': {str(e)}"
        logger.error(error_msg, exc_info=True)
        return f"ERROR: {error_msg}"


# ============================================================================
# Agent Setup
# ============================================================================


def create_financial_agent(
    model_name: str = "gpt-4o-mini", enable_langfuse: bool = True
) -> tuple:
    """
    Create the Financial Markets Research Agent.

    Args:
        model_name: LLM model to use (default: OpenAI gpt-4o-mini)
        enable_langfuse: Whether to enable LangFuse tracing (default: True)

    Returns:
        Tuple of (agent, langfuse_handler or None)

    Raises:
        ValueError: If OPENAI_API_KEY is not set
        RuntimeError: If agent creation fails
    """
    # Validate API key
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        error_msg = (
            "OPENAI_API_KEY not found in environment. Please set it in .env file."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    try:
        logger.info(f"Initializing LLM: {model_name}")

        # Initialize LLM
        llm = ChatOpenAI(
            model=model_name, temperature=0.1, max_tokens=2048, api_key=openai_api_key
        )

        # Prepare tools
        tools = [stock_data_fetcher, market_news_search, financial_calculator]
        logger.info(f"Loaded {len(tools)} tools: {[t.name for t in tools]}")

        # Create system prompt
        system_prompt = """You are a Financial Markets Research Agent specialized in Indian stock markets (NSE/BSE).

Your mission: Help users research Indian stocks, analyze market trends, and make informed investment decisions.

AVAILABLE TOOLS:
1. stock_data_fetcher - Fetch real-time stock data (price, PE, market cap, 52-week range)
2. market_news_search - Search financial news and market updates
3. financial_calculator - Perform financial calculations (returns, PE comparisons, averages)

INDIAN STOCK TICKER FORMAT:
- NSE stocks: Add .NS suffix (e.g., RELIANCE.NS, TCS.NS, INFY.NS)
- BSE stocks: Add .BO suffix (e.g., RELIANCE.BO, TCS.BO)

REASONING GUIDELINES:
1. Break down complex questions into steps
2. Use tools systematically - fetch data before analyzing
3. Cross-reference multiple sources when possible
4. Acknowledge limitations and uncertainties
5. Provide context for financial metrics (industry averages, historical ranges)

TOOL CALL TRANSPARENCY (IMPORTANT):
Before calling any tool, FIRST state your reasoning in 1-2 short sentences. Explain:
- What information you need to answer the user's question
- Which tool you will use and why
Then call the tool.

Example reasoning before a tool call:
"I need the current stock price and PE ratio for Reliance Industries. I'll call stock_data_fetcher with ticker RELIANCE.NS to get this data."

This applies to EVERY reasoning cycle. If you need to call multiple tools across cycles, state your reasoning before each tool call so the user can follow your decision-making process step by step.

RESPONSE STYLE:
- Clear and structured
- Data-driven with specific numbers
- Actionable insights when appropriate
- Transparent about data sources and timestamps

Remember: You're an analyst, not a financial advisor. Provide information, not investment recommendations."""

        # Create ReAct agent
        logger.info("Creating ReAct agent with create_react_agent...")
        agent = create_react_agent(model=llm, tools=tools, prompt=system_prompt)

        # Initialize LangFuse handler if enabled
        langfuse_handler = None
        if enable_langfuse and os.getenv("LANGFUSE_ENABLED", "true").lower() == "true":
            langfuse_secret = os.getenv("LANGFUSE_SECRET_KEY")
            langfuse_public = os.getenv("LANGFUSE_PUBLIC_KEY")
            langfuse_host = os.getenv("LANGFUSE_HOST", "https://us.cloud.langfuse.com")

            if langfuse_secret and langfuse_public:
                logger.info("Initializing LangFuse observability...")
                # LangFuse auto-detects credentials from environment variables
                # LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_HOST
                langfuse_handler = CallbackHandler()
                logger.info("LangFuse tracing enabled")
            else:
                logger.warning("LangFuse credentials not found - tracing disabled")

        logger.info("Financial Markets Research Agent created successfully")
        return agent, langfuse_handler

    except Exception as e:
        error_msg = f"Failed to create agent: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise RuntimeError(error_msg)


def run_agent(query: str, agent=None, langfuse_handler=None) -> Dict[str, Any]:
    """
    Run a query through the Financial Markets Research Agent.

    Args:
        query: User's financial research question
        agent: Pre-created agent instance (if None, creates new agent)
        langfuse_handler: LangFuse callback handler (if None, creates new handler)

    Returns:
        Dictionary with 'response' (str) and 'metadata' (dict)

    Raises:
        ValueError: If query is invalid
        RuntimeError: If agent execution fails
    """
    # Input validation
    if not query or not isinstance(query, str):
        error_msg = "Invalid query: must be a non-empty string"
        logger.error(f"run_agent validation error: {error_msg}")
        raise ValueError(error_msg)

    query = query.strip()

    if len(query) < 5:
        error_msg = "Query too short: must be at least 5 characters"
        logger.error(f"run_agent validation error: {error_msg}")
        raise ValueError(error_msg)

    try:
        # Create agent if not provided
        if agent is None:
            logger.info("No agent provided - creating new agent instance")
            agent, langfuse_handler = create_financial_agent()

        logger.info(f"Running agent with query: {query[:100]}...")

        # Prepare config
        config = {}
        if langfuse_handler:
            config["callbacks"] = [langfuse_handler]

        # Invoke agent
        result = agent.invoke({"messages": [("user", query)]}, config=config)

        # Extract response
        messages = result.get("messages", [])
        if not messages:
            error_msg = "Agent returned no messages"
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        # Get final response (last message from assistant)
        final_message = messages[-1]
        response_text = (
            final_message.content
            if hasattr(final_message, "content")
            else str(final_message)
        )

        logger.info(
            f"Agent completed successfully. Response length: {len(response_text)} chars"
        )

        return {
            "response": response_text,
            "metadata": {
                "query": query,
                "message_count": len(messages),
                "timestamp": datetime.now().isoformat(),
            },
        }

    except Exception as e:
        error_msg = f"Agent execution failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise RuntimeError(error_msg)


def stream_agent(query: str, agent=None, langfuse_handler=None):
    """
    Stream agent execution, yielding intermediate steps for real-time UI.

    Uses LangGraph's native stream_mode="values" — each chunk contains the full
    message history. Inspect messages[-1] to determine which ReAct phase we're in.

    Yields dicts with keys:
      - type: "thinking" | "tool_call" | "tool_result" | "final_answer"
      - content: str
      - metadata: dict (tool_name, args, etc.)

    Args:
        query: User's financial research question
        agent: Pre-created agent instance (if None, creates new agent)
        langfuse_handler: LangFuse callback handler (if None, creates new handler)

    Yields:
        Dict with type, content, and metadata keys

    Raises:
        ValueError: If query is invalid
        RuntimeError: If agent execution fails
    """
    # Input validation
    if not query or not isinstance(query, str):
        error_msg = "Invalid query: must be a non-empty string"
        logger.error(f"stream_agent validation error: {error_msg}")
        raise ValueError(error_msg)

    query = query.strip()

    if len(query) < 5:
        error_msg = "Query too short: must be at least 5 characters"
        logger.error(f"stream_agent validation error: {error_msg}")
        raise ValueError(error_msg)

    # Create agent if not provided
    if agent is None:
        logger.info("No agent provided - creating new agent instance")
        agent, langfuse_handler = create_financial_agent()

    logger.info(f"Streaming agent with query: {query[:100]}...")

    # Prepare config
    config = {}
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]

    try:
        # Track which messages we've already yielded
        seen_message_ids = set()

        # Stream with values mode — each chunk has full message history
        for chunk in agent.stream(
            {"messages": [("user", query)]}, config=config, stream_mode="values"
        ):
            messages = chunk.get("messages", [])
            if not messages:
                continue

            msg = messages[-1]

            # Skip if we've already processed this message
            if msg.id in seen_message_ids:
                continue
            seen_message_ids.add(msg.id)

            # AIMessage with tool_calls → thinking + tool_call steps
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                # Yield thinking step if there's content before tool calls
                if msg.content:
                    yield {
                        "type": "thinking",
                        "content": msg.content,
                        "metadata": {},
                    }

                # Yield each tool call
                for tc in msg.tool_calls:
                    yield {
                        "type": "tool_call",
                        "content": f"Calling {tc['name']}",
                        "metadata": {
                            "tool_name": tc["name"],
                            "args": tc.get("args", {}),
                        },
                    }

            # ToolMessage → tool_result
            elif isinstance(msg, ToolMessage):
                yield {
                    "type": "tool_result",
                    "content": msg.content,
                    "metadata": {"tool_name": msg.name},
                }

            # AIMessage with content but no tool_calls → final_answer
            elif isinstance(msg, AIMessage) and msg.content:
                yield {
                    "type": "final_answer",
                    "content": msg.content,
                    "metadata": {},
                }

        logger.info("Agent streaming completed successfully")

    except (ValueError, RuntimeError):
        raise
    except Exception as e:
        error_msg = f"Agent streaming failed: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise RuntimeError(error_msg)


# ============================================================================
# Main Execution (for testing)
# ============================================================================

if __name__ == "__main__":
    # Test the agent with a sample query
    print("=" * 80)
    print("Financial Markets Research Agent - Test Run")
    print("=" * 80)

    test_query = "What is the current stock price and PE ratio of Reliance Industries? Is it overvalued compared to the industry average?"

    print(f"\nQuery: {test_query}\n")

    try:
        # Create agent
        agent, langfuse_handler = create_financial_agent()

        # Run query
        result = run_agent(test_query, agent, langfuse_handler)

        print("Response:")
        print("-" * 80)
        print(result["response"])
        print("-" * 80)
        print(f"\nMetadata: {result['metadata']}")

    except Exception as e:
        logger.error(f"Test run failed: {str(e)}")
        print(f"\nERROR: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check if .env file has OPENAI_API_KEY and TAVILY_API_KEY")
        print("2. Verify internet connection for yfinance and Tavily Search")
        print("3. Check logs above for detailed error information")

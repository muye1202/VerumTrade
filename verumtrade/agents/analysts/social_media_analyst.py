from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import time
import json
from verumtrade.agents.utils.agent_runtime.agent_utils import get_news, get_company_news_window, get_news_sentiment, get_social_posts
from verumtrade.agents.utils.agent_runtime.time_horizon import get_time_horizon_spec
from verumtrade.agents.utils.market_data.bundle_tools import (
    get_sentiment_data_bundle,
    select_bundle_first_tools,
)
from verumtrade.dataflows.config import get_config
from verumtrade.agents.analysts.research_loop import run_analyst_research_turn
from verumtrade.agents.analysts.workbench import build_minimum_evidence_question


def create_social_media_analyst(llm):
    def social_media_analyst_node(state):
        if state.get("sentiment_report"):
            return {
                "sentiment_report": state["sentiment_report"],
            }

        current_date = state["trade_date"]
        ticker = state["company_of_interest"]
        company_name = state["company_of_interest"]
        portfolio_context = state.get("portfolio_context", "")
        spec = get_time_horizon_spec(state.get("time_horizon"))
        holding_text = spec.label
        window_text = f"the next {spec.weeks_range[0]}–{spec.weeks_range[1]} weeks"

        enable_bundle_tools = bool(get_config().get("enable_bundle_tools", True))
        fallback_tools = [
            get_news,
            get_company_news_window,
            get_news_sentiment,
            get_social_posts,
        ]
        first_round_tools = select_bundle_first_tools(
            get_sentiment_data_bundle,
            fallback_tools,
            enable_bundle_tools=enable_bundle_tools,
            rounds_used=0,
        )
        first_round_question = build_minimum_evidence_question(
            "sentiment",
            getattr(get_sentiment_data_bundle, "name", "get_sentiment_data_bundle")
            if enable_bundle_tools
            else None,
        )

        system_message = (
            f"You are a sentiment/attention analyst supporting a {holding_text} swing trade. Use the available data sources (news + any sentiment fields returned by the vendor) as a proxy for crowd attention and narrative momentum."
            "\n\nImportant: Social posts (Reddit via Arctic Shift, Bluesky) come from `get_social_posts` / the `social_posts` bundle section. If that section is missing, empty or marked partial, say so plainly and avoid claiming you analyzed social posts you did not see. Post counts are a rough attention gauge, not a full census (keyword title search only)."
            "\n\nWorkflow (tool-first, then write):"
            f"\n1) Pull the last ~{spec.sentiment_lookback_days} days of company news using `get_company_news_window(ticker=<ticker>, curr_date=<current_date>, look_back_days={spec.sentiment_lookback_days})` (fallback: `get_news`)."
            "\n2) Pull structured sentiment metrics using `get_news_sentiment(ticker=<ticker>, curr_date=<current_date>)` and social posts using `get_social_posts(ticker=<ticker>, curr_date=<current_date>)`."
            "\n3) Extract: dominant narrative themes, sentiment trajectory, disagreement/polarization, and any abrupt sentiment shifts using Finnhub numerical sentiment and buzz metrics or GDELT article tone when available, plus Reddit/Bluesky post counts and mention share."
            "\n4) Write the final report **without** further tool calls."
            "\n5) Prefer one batched tool-call response. If `get_sentiment_data_bundle` is available, use it first."
            "\n6) Follow-up lookups happen only through the workbench: name the open question and its cheapest_tool in your ledger."
            "\n\nReport requirements (trade-relevant and specific):"
            "\n- Narrative map: top 3 themes (what/why/so-what)."
            "\n- Sentiment: direction over time; identify any inflection points and what triggered them."
            "\n- Reflexivity risk: how sentiment could drive short-term flow (breakouts, squeezes, fades)."
            f"\n- Watch items: 3 concrete headlines/posts-types that would likely move the stock over {window_text}."
            "\n- Do not output `FINAL TRANSACTION PROPOSAL`; provide domain bias and evidence only. The trader/risk judge owns executable BUY/HOLD/SELL decisions."
            "\n\nEnd with a compact Markdown table: theme, sentiment (bull/bear), confidence, catalyst/watch item, and likely price reaction."
        )
        context_tail = ""

        if portfolio_context:
            context_tail += (
                "\n\n---\nCURRENT PORTFOLIO CONTEXT (live brokerage snapshot):\n"
                + str(portfolio_context)
                + "\n\n**CRITICAL** Execution note: The system can place MARKET (execute now) or conditional orders (LIMIT/STOP/STOP_LIMIT/TRAILING_STOP). Your report MUST provide concrete numeric levels for: (1) entry/trigger, (2) stop-loss, (3) take-profit, and (4) holding horizon or time-stop for hold management. This applies to both active BUY/SELL setups and HOLD/watch scenarios. If confidence is low, still provide bounded watch levels and explicit invalidation logic instead of omitting levels.\n---"
            )

        def compose_prompt(workbench_block, tools):
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a helpful AI assistant, collaborating with other assistants."
                        " Use the provided tools to progress towards answering the question."
                        " If you are unable to fully answer, that's OK; another assistant with different tools"
                        " will help where you left off. Execute what you can to make progress."
                        " You have access to the following tools: {tool_names}.\n{system_message}"
                        "For your reference, the current date is {current_date}. The current company we want to analyze is {ticker}",
                    ),
                    MessagesPlaceholder(variable_name="messages"),
                ]
            )
            return prompt.partial(
                system_message=system_message
                + "\n\n---\nANALYST WORKBENCH DISCOVERY LANE:\n"
                + workbench_block
                + context_tail,
                tool_names=", ".join(tool.name for tool in tools),
                current_date=current_date,
                ticker=ticker,
            )

        return run_analyst_research_turn(
            state,
            llm,
            counter_key="social",
            domain="sentiment",
            compose_prompt=compose_prompt,
            first_round_tools=first_round_tools,
            first_round_question=first_round_question,
            follow_up_tools=fallback_tools,
        )

    return social_media_analyst_node

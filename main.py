"""
main.py — AutoStream Agent CLI
================================
Run:  python main.py
Set GOOGLE_API_KEY in a .env file before running.
"""

import sys
from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

BANNER = f"""
{Fore.CYAN}{'='*60}
  🎬  AutoStream AI Sales Assistant  (powered by Groq · LLaMA 3.3 70B)
{'='*60}{Style.RESET_ALL}
{Fore.YELLOW}  Type your message and press Enter.
  Commands: 'quit' or 'exit' to stop | 'reset' to start over
{Fore.CYAN}{'='*60}{Style.RESET_ALL}
"""


def _intent_badge(intent: str) -> str:
    colors = {
        "greeting":        Fore.BLUE,
        "product_inquiry": Fore.MAGENTA,
        "high_intent":     Fore.GREEN,
        "unknown":         Fore.WHITE,
    }
    color = colors.get(intent, Fore.WHITE)
    return f"{color}[{intent.upper()}]{Style.RESET_ALL}"


def main() -> None:
    # Lazy import so env check happens after dotenv loads
    from agent import AutoStreamAgent

    print(BANNER)

    agent = AutoStreamAgent()
    turn = 0

    while True:
        try:
            user_input = input(f"{Fore.WHITE}You: {Style.RESET_ALL}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Fore.YELLOW}Goodbye! 👋{Style.RESET_ALL}")
            sys.exit(0)

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("quit", "exit", "q"):
            print(f"{Fore.YELLOW}Thanks for chatting! Goodbye 👋{Style.RESET_ALL}")
            break
        if cmd == "reset":
            from agent import AutoStreamAgent as _A  # noqa: F401
            agent = _A()
            turn = 0
            print(f"{Fore.CYAN}[Session reset]{Style.RESET_ALL}\n")
            continue

        turn += 1
        response = agent.chat(user_input)
        badge = _intent_badge(agent.current_intent)

        print(f"\n{badge}")
        print(f"{Fore.CYAN}Alex:{Style.RESET_ALL} {response}\n")

        if agent.lead_captured:
            print(
                f"{Fore.GREEN}✅ Lead capture complete! "
                f"Conversation continues…{Style.RESET_ALL}\n"
            )


if __name__ == "__main__":
    main()

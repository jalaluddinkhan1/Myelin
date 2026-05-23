"""
Myelin CLI — management commands for the cognitive memory system.

Usage:
    myelin migrate          Run database migrations (alembic upgrade head)
    myelin health           Check health of all backend services
    myelin version          Print version
    myelin agent list       List all agents with memory counts
    myelin agent forget ID  GDPR erasure — delete all memories for an agent
"""

from __future__ import annotations

import asyncio
import sys


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="myelin",
        description="Myelin — Universal Cognitive Memory Adapter",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("version", help="Print version")
    sub.add_parser("migrate", help="Run database migrations")
    sub.add_parser("health", help="Check backend service health")

    agent_p = sub.add_parser("agent", help="Agent management")
    agent_sub = agent_p.add_subparsers(dest="agent_command")
    agent_sub.add_parser("list", help="List agents")
    forget_p = agent_sub.add_parser("forget", help="GDPR erasure for an agent")
    forget_p.add_argument("agent_id", help="Agent ID to erase")

    args = parser.parse_args()

    if args.command == "version":
        from myelin import __version__
        print(f"myelin {__version__}")

    elif args.command == "migrate":
        import subprocess
        result = subprocess.run(["alembic", "upgrade", "head"], check=False)
        sys.exit(result.returncode)

    elif args.command == "health":
        asyncio.run(_cmd_health())

    elif args.command == "agent" and args.agent_command == "list":
        asyncio.run(_cmd_agent_list())

    elif args.command == "agent" and args.agent_command == "forget":
        asyncio.run(_cmd_agent_forget(args.agent_id))

    else:
        parser.print_help()


async def _cmd_health() -> None:
    from myelin.core.config import get_config
    from myelin.fabric.fabric import HybridMemoryFabric

    config = get_config()
    fabric = HybridMemoryFabric.from_config(config)
    await fabric.connect()
    health = await fabric.health_check()
    await fabric.disconnect()

    all_ok = all(health.values())
    for store, ok in health.items():
        status = "OK" if ok else "FAIL"
        print(f"  {store:<20} {status}")

    sys.exit(0 if all_ok else 1)


async def _cmd_agent_list() -> None:
    from myelin.core.config import get_config
    from myelin.fabric.fabric import HybridMemoryFabric

    config = get_config()
    fabric = HybridMemoryFabric.from_config(config)
    await fabric.connect()
    counts = await fabric.count_all(config.agent_id)
    await fabric.disconnect()

    print(f"Agent: {config.agent_id}")
    for mem_type, count in counts.items():
        print(f"  {mem_type:<20} {count}")


async def _cmd_agent_forget(agent_id: str) -> None:
    from myelin.core.config import get_config
    from myelin.fabric.fabric import HybridMemoryFabric

    confirm = input(
        f"This will permanently delete ALL memories for agent '{agent_id}'. "
        "Type the agent ID to confirm: "
    )
    if confirm.strip() != agent_id:
        print("Aborted.")
        sys.exit(1)

    config = get_config()
    fabric = HybridMemoryFabric.from_config(config)
    await fabric.connect()
    counts = await fabric.delete_agent_data(agent_id)
    await fabric.disconnect()

    total = sum(counts.values())
    print(f"Erased {total} memories for agent '{agent_id}'.")
    for mem_type, count in counts.items():
        if count:
            print(f"  {mem_type:<20} {count} deleted")

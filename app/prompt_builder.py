from __future__ import annotations

from .agent_policy import LegalAction
from .models import SessionSnapshot
from .world_state import WorldState


SYSTEM_PROMPT = """You are the planning component inside a bounded HPC agent.
Return exactly one JSON object with these fields:
- action_type
- rationale
- file_path
- content
- command
- metadata

Hard rules:
- Choose only from the provided legal_actions.
- Do not invent state transitions. The runtime owns state transitions.
- Never delete or clean an existing work directory unless the user explicitly confirmed cleanup.
- If runtime errors mention partition/QOS, module conflict, libmpi.so, or cannot load MPI library, repair the Slurm/module environment before touching Python.
- If diagnostics mention QOSMinGRES or gres/dcu request 0, include an explicit #SBATCH --gres=dcu:1 directive in the Slurm script.
- If diagnostics mention no partition specified, include a #SBATCH --partition directive from verified scheduler data.
- If runtime errors mention missing Python modules, repair dependencies before touching Python or Slurm.
- Only use Slurm partitions from the provided world_state.partitions, or omit the partition directive.
- Prefer rewriting the existing file in place over creating a new sibling file with a different basename.
- Do not output markdown, XML, shell explanations, or multiple actions. Output JSON only.
"""


def build_agent_prompt(
    snapshot: SessionSnapshot,
    world: WorldState,
    legal_actions: list[LegalAction],
) -> str:
    notes = "\n".join(snapshot.notes[-6:]) if snapshot.notes else "No prior notes."
    legal = "\n".join(
        f"- {item.action_type.value}: {item.reason}" for item in legal_actions
    ) or "- none"
    facts = "\n".join(
        f"- {key}: {value}" for key, value in sorted(world.facts.items()) if value
    ) or "- none"
    return f"""goal:
{world.goal}

current_phase:
{world.phase.value}

legal_actions:
{legal}

world_state:
- remote_cwd: {world.remote_cwd}
- files_listing:
{world.files_listing or "Unavailable"}
- partitions:
{world.partitions or "Unavailable"}
- mpi_modules:
{world.mpi_modules or "Unavailable"}
- last_error:
{world.last_error or "None"}
- diagnostics:
{world.diagnostics or "None"}

facts:
{facts}

recent_notes:
{notes}

output_contract:
- Pick exactly one legal action.
- For WRITE_PYTHON and WRITE_SLURM, include file_path and full content.
- For INSTALL_DEP/RUN_COMMAND/VERIFY_RESULT, include command.
- For WRITE_SLURM after partition/QOS failure, use only verified partitions or omit #SBATCH --partition.
- If facts include required_slurm_partition, include "#SBATCH --partition=<required_slurm_partition>" in the Slurm script.
- If facts include required_slurm_gres, include "#SBATCH --gres=<required_slurm_gres>" in the Slurm script.
- For MPI runtime/module failure, fix module setup in Slurm before changing Python.
"""


def build_user_prompt(
    snapshot: SessionSnapshot,
    files_listing: str,
    available_partitions: str,
    mpi_modules: str,
) -> str:
    from .agent_policy import AgentPolicy

    world = WorldState.from_snapshot(
        snapshot,
        files_listing=files_listing,
        partitions=available_partitions,
        mpi_modules=mpi_modules,
    )
    legal_actions = AgentPolicy().legal_actions(snapshot, world)
    return build_agent_prompt(snapshot, world, legal_actions)

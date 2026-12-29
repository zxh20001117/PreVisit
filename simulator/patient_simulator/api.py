"""HTTP adapters for the caller-owned, stateless patient simulator."""

from typing import Annotated

from fastapi import FastAPI, Header, HTTPException

from patient_simulator.config import Settings, get_settings
from patient_simulator.initialization import init
from patient_simulator.llm import (
    ChatModel,
    ModelGatewayError,
    OpenAICompatibleChatModel,
)
from patient_simulator.schemas import (
    HealthResponse,
    SimulationRequest,
    SimulationResponse,
)
from patient_simulator.service import SimulationStateError, simulate
from patient_simulator.state import InitializationRequest, StateInfo

TraceHeader = Annotated[str | None, Header(alias="X-Trace-Id")]
RpcHeader = Annotated[str | None, Header(alias="X-Request-Id")]


def create_app(settings: Settings | None = None, model: ChatModel | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    resolved_model = model or OpenAICompatibleChatModel(resolved_settings)
    app = FastAPI(title="Patient Simulator")

    @app.get("/healthz", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/init", response_model=StateInfo)
    @app.post("/initialize", response_model=StateInfo)
    async def initialize_episode(
        request: InitializationRequest | None = None,
        trace_id: TraceHeader = None,
        request_id: RpcHeader = None,
    ) -> dict:
        try:
            return await init(request, model=resolved_model, trace_id=trace_id, rpc_id=request_id)
        except ModelGatewayError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/simulate", response_model=SimulationResponse)
    async def simulate_episode(
        request: SimulationRequest,
        trace_id: TraceHeader = None,
        request_id: RpcHeader = None,
    ) -> SimulationResponse:
        try:
            return await simulate(
                request.agent_utterance,
                [turn.model_dump() for turn in request.dialogue_history],
                request.state_info, model=resolved_model,
                agent_declaration=request.agent_declaration,
                trace_id=trace_id, rpc_id=request_id,
            )
        except ModelGatewayError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (SimulationStateError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return app


app = create_app()

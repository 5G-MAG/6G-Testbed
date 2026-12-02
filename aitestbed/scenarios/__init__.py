"""
Traffic Scenarios for the 6G AI Traffic Testbed.

Each scenario represents a distinct AI service interaction pattern.
"""

from .base import BaseScenario, ScenarioResult
from .chat import ChatScenario
from .chat_token import ChatTokenScenario
from .agent import (
    BaseAgentScenario,
    MCPToolExecutor,
    ShoppingAgentScenario,
    WebSearchAgentScenario,
    GeneralAgentScenario,
)
from .image import ImageGenerationScenario
from .media import (VideoGenerationScenario, ImageEnhancementScenario,
                    MeasuredImageGenerationScenario, MeasuredChatScenario, VisualAssistantScenario)
from .multimodal import MultimodalScenario
from .video import VideoUnderstandingScenario
from .computer_use import ComputerUseScenario
from .direct_search import (
    DirectSearchClient,
    DirectWebSearchScenario,
    ParallelSearchBenchmarkScenario,
    SearchEngine,
    SearchResult,
    ThreadedSearchExecutor,
    ThreadedSearchResult,
)
from .music_agent import MusicAgentScenario, MusicResearchAgentScenario
from .playwright_agent import PlaywrightAgentScenario
from .trading_agent import TradingAgentScenario
from .weather_agent import WeatherAgentScenario, NavigationWeatherAgentScenario
from .maps_agent import MapsAgentScenario
from .exa_search_agent import ExaSearchAgentScenario
from .twilio_agent import TwilioCommunicationAgentScenario
from .smart_home_agent import SmartHomeAgentScenario
from .realtime import (
    RealtimeConversationScenario,
    RealtimeWebRTCConversationScenario,
    RealtimeAudioScenario,
    RealtimeAudioWebRTCScenario,
)
from .realtime_video import RealtimeVideoUnderstandingScenario
from .openclaw_agent import OpenClawScenario
from .a2a_agent import (
    A2ASingleTaskScenario,
    A2AStreamingScenario,
    A2AMultiAgentScenario,
)
from .encoder_placement import EncoderPlacementScenario
from .encoder_placement_concurrent import EncoderPlacementConcurrentScenario
from .encoder_placement_qwen36 import EncoderPlacementQwen36Scenario
from .encoder_placement_concurrent_qwen36 import (
    EncoderPlacementConcurrentQwen36Scenario,
)

__all__ = [
    "BaseScenario",
    "ScenarioResult",
    "ChatScenario",
    "BaseAgentScenario",
    "MCPToolExecutor",
    "ShoppingAgentScenario",
    "WebSearchAgentScenario",
    "GeneralAgentScenario",
    "ImageGenerationScenario",
    "VideoGenerationScenario",
    "ImageEnhancementScenario",
    "MeasuredImageGenerationScenario",
    "MeasuredChatScenario",
    "VisualAssistantScenario",
    "MultimodalScenario",
    "VideoUnderstandingScenario",
    "ComputerUseScenario",
    # Music agent (Spotify MCP)
    "MusicAgentScenario",
    "MusicResearchAgentScenario",
    # Playwright browser automation agent
    "PlaywrightAgentScenario",
    # Trading / market data agent (Alpaca MCP)
    "TradingAgentScenario",
    # Weather / environment agent (Open-Meteo, no API key)
    "WeatherAgentScenario",
    # Combined navigation + weather agent (Google Maps + Open-Meteo)
    "NavigationWeatherAgentScenario",
    # Maps / navigation agent (Google Maps)
    "MapsAgentScenario",
    # Exa.ai search agent
    "ExaSearchAgentScenario",
    # Twilio communications agent (SMS / WhatsApp)
    "TwilioCommunicationAgentScenario",
    # Smart home agent (Home Assistant)
    "SmartHomeAgentScenario",
    # Direct search (no MCP)
    "DirectSearchClient",
    "DirectWebSearchScenario",
    "ParallelSearchBenchmarkScenario",
    "SearchEngine",
    "SearchResult",
    "ThreadedSearchExecutor",
    "ThreadedSearchResult",
    # Real-time conversational AI
    "RealtimeConversationScenario",
    "RealtimeWebRTCConversationScenario",
    "RealtimeAudioScenario",
    "RealtimeAudioWebRTCScenario",
    # Real-time video understanding (local VLM over WebRTC)
    "RealtimeVideoUnderstandingScenario",
    # Chat with token ID transmission
    "ChatTokenScenario",
    # OpenClaw local personal-assistant agent
    "OpenClawScenario",
    # A2A (Agent2Agent protocol)
    "A2ASingleTaskScenario",
    "A2AStreamingScenario",
    "A2AMultiAgentScenario",
    # Encoder placement (server-side vs terminal-side visual encoder)
    "EncoderPlacementScenario",
    # Encoder placement under concurrency (sidecar 8012)
    "EncoderPlacementConcurrentScenario",
    # Encoder placement, Qwen3.6 sibling (serial sidecar 8004)
    "EncoderPlacementQwen36Scenario",
    # Encoder placement, Qwen3.6 sibling (concurrent sidecar 8014)
    "EncoderPlacementConcurrentQwen36Scenario",
]

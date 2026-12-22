import asyncio
import logging

from dotenv import load_dotenv
from prompt import AGENT_INSTRUCTIONS, GREETING_INSTRUCTIONS
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
    room_io,
)
from livekit.plugins import (
    ai_coustics,
    openai,
)

logger = logging.getLogger("agent-bloom-linen-customer-support-agent")

load_dotenv(".env.local")


class DefaultAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=AGENT_INSTRUCTIONS)

    async def on_enter(self):
        await self.session.generate_reply(
            instructions=GREETING_INSTRUCTIONS,
            allow_interruptions=True,
        )


server = AgentServer()


@server.rtc_session(agent_name="bloom-linen-customer-support-agent")
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        stt=openai.STT(model="gpt-4o-mini-transcribe", language="en"),
        llm=openai.LLM(
            model="gpt-4o-mini"
        ),
        tts=openai.TTS(
            model="gpt-4o-mini-tts",
            voice="nova",
            speed=1.15,
            instructions="Speak at a brisk, energetic, and friendly pace without long pauses."
        ),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            preemptive_generation={"enabled": True},
        ),
        vad=inference.VAD(),
        # Mark the user as away if they remain silent for 45 seconds
        user_away_timeout=45.0,
    )

    # Background timer: warn at 2.5 minutes (150s) and end the session at 3 minutes (180s)
    async def enforce_session_limit():
        try:
            # Wait 150 seconds (2.5 minutes) before giving the 30-second warning
            await asyncio.sleep(150)
            await session.say(
                "Just a quick heads up, we have about 30 seconds left in our session. Let me know if you have one final question!",
                allow_interruptions=True,
            )

            # Wait the remaining 30 seconds (total 180 seconds = 3 minutes)
            await asyncio.sleep(30)
            await session.say(
                "Our 3-minute session has ended. Thank you for reaching out to Bloom Linen, goodbye!",
                allow_interruptions=False,
            )
            await asyncio.sleep(1)
            await session.aclose()
        except asyncio.CancelledError:
            pass

    limit_task = asyncio.create_task(enforce_session_limit())

    # Close the session early if the user becomes inactive/away
    @session.on("user_state_changed")
    def on_user_state_changed(ev):
        if ev.new_state == "away":
            logger.info("User is away, closing session to save minutes.")
            limit_task.cancel()
            asyncio.create_task(session.aclose())

    # Clean up and cancel the background timer when the session closes
    @session.on("close")
    def on_close(ev):
        limit_task.cancel()

    await session.start(
        agent=DefaultAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            # Close the session and delete the room immediately when the user disconnects
            close_on_disconnect=True,
            delete_room_on_close=True,
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S,
                ),
            ),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)

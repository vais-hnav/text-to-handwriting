from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageOps, UnidentifiedImageError

from src.local_store import (
    add_generation,
    add_sample,
    authenticate_user,
    cleanup_expired_guest_sessions,
    create_session,
    create_user,
    delete_sample,
    delete_session,
    generation_output_dir,
    get_generation,
    get_sample,
    get_session,
    get_user,
    init_db,
    list_generations,
    list_samples,
    migrate_owner,
    owner_key_for_session,
    sample_count,
)
from src import config
from src.model_engine import DiffusionPenEngine
from src.text_generation import generate_page, save_generation_outputs

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

SESSION_COOKIE = config.SESSION_COOKIE_NAME

engine_load_error: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    cleanup_expired_guest_sessions()
    if config.PRELOAD_MODEL:
        try:
            get_engine()
        except Exception as exc:
            logger.exception("Model preload failed.")
            set_engine_error(exc)
    yield


app = FastAPI(title="Handwriting Studio", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
engine: DiffusionPenEngine | None = None


def set_engine_error(exc: Exception) -> None:
    global engine_load_error
    engine_load_error = str(exc)


def get_engine() -> DiffusionPenEngine:
    global engine, engine_load_error
    if engine is None:
        engine = DiffusionPenEngine().load()
        engine_load_error = None
    return engine


def resolve_session(request: Request) -> tuple[str, object, object | None, str | None]:
    session_id = request.cookies.get(SESSION_COOKIE)
    session = get_session(session_id)
    new_session_id = None
    if session is None:
        session_id = create_session()
        new_session_id = session_id
        session = get_session(session_id)
    if session is None:
        raise RuntimeError("Could not create session.")
    user = get_user(session["user_id"])
    return owner_key_for_session(session), session, user, new_session_id


def ensure_session(request: Request) -> tuple[str, object, object | None]:
    owner_key, session, user, _ = resolve_session(request)
    return owner_key, session, user


def redirect_with_cookie(url: str, session_id: str | None = None) -> RedirectResponse:
    response = RedirectResponse(url, status_code=303)
    if session_id:
        response.set_cookie(
            SESSION_COOKIE,
            session_id,
            httponly=True,
            samesite="lax",
            secure=config.SESSION_COOKIE_SECURE,
            max_age=config.SESSION_COOKIE_MAX_AGE,
        )
    return response


def prepare_uploaded_image(filename: str | None, content: bytes) -> tuple[str, bytes]:
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise ValueError(f"Please keep each upload under {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        image = Image.open(BytesIO(content))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Please upload a valid PNG or JPG handwriting image.") from exc

    if image.width * image.height > config.MAX_UPLOAD_PIXELS:
        image.thumbnail((4000, 4000), Image.Resampling.LANCZOS)

    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    clean_stem = Path(filename or "sample").stem or "sample"
    return f"{clean_stem}.png", output.getvalue()


def validate_text_length(text: str, limit: int, field_name: str) -> str:
    normalized = " ".join(text.strip().split())
    if not normalized:
        raise ValueError(f"Please provide {field_name}.")
    if len(normalized) > limit:
        raise ValueError(f"Please keep {field_name} under {limit} characters.")
    return normalized


@app.get("/healthz")
def healthz() -> JSONResponse:
    return JSONResponse({"status": "ok", "environment": config.APP_ENV})


@app.get("/readyz")
def readyz() -> JSONResponse:
    if engine is not None:
        return JSONResponse({"status": "ready", "device": engine.device})
    if engine_load_error:
        return JSONResponse({"status": "degraded", "error": engine_load_error}, status_code=503)
    if not config.PRELOAD_MODEL:
        return JSONResponse({"status": "ready", "mode": "lazy"})
    return JSONResponse({"status": "starting"}, status_code=503)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request, notice: str | None = None, error: str | None = None) -> HTMLResponse:
    owner_key, _, user, new_session_id = resolve_session(request)
    samples = list_samples(owner_key)
    generations = list_generations(owner_key)
    response = templates.TemplateResponse(
        request,
        "index.html",
        {
            "owner_key": owner_key,
            "user": user,
            "samples": samples,
            "labelled_sample_count": sum(1 for sample in samples if sample["transcription"]),
            "generations": generations,
            "device": DiffusionPenEngine.detect_device(),
            "model_error": engine_load_error,
            "sample_limit": config.MAX_SAMPLES_PER_OWNER,
            "notice": notice,
            "error": error,
        },
    )
    if new_session_id:
        response.set_cookie(
            SESSION_COOKIE,
            new_session_id,
            httponly=True,
            samesite="lax",
            secure=config.SESSION_COOKIE_SECURE,
            max_age=config.SESSION_COOKIE_MAX_AGE,
        )
    return response


@app.post("/auth/register")
async def register(request: Request, email: str = Form(...), password: str = Form(...)) -> RedirectResponse:
    if len(password) < 8:
        return redirect_with_cookie("/?error=Password must be at least 8 characters.")
    email = email.strip().lower()
    if len(email) > 254 or "@" not in email:
        return redirect_with_cookie("/?error=Please enter a valid email address.")
    old_owner_key, old_session, _ = ensure_session(request)
    try:
        user = create_user(email, password)
    except Exception:
        return redirect_with_cookie("/?error=That email is already registered.")
    session_id = create_session(user_id=user["id"], is_guest=False)
    migrate_owner(old_owner_key, f"user:{user['id']}")
    delete_session(old_session["id"])
    return redirect_with_cookie("/?notice=Account created. Your guest work moved with you.", session_id)


@app.post("/auth/login")
async def login(request: Request, email: str = Form(...), password: str = Form(...)) -> RedirectResponse:
    old_owner_key, old_session, _ = ensure_session(request)
    user = authenticate_user(email.strip().lower(), password)
    if user is None:
        return redirect_with_cookie("/?error=Invalid email or password.")
    session_id = create_session(user_id=user["id"], is_guest=False)
    migrate_owner(old_owner_key, f"user:{user['id']}")
    delete_session(old_session["id"])
    return redirect_with_cookie("/?notice=Signed in. Any guest work has been moved into your account.", session_id)


@app.post("/auth/logout")
async def logout(request: Request) -> RedirectResponse:
    session_id = request.cookies.get(SESSION_COOKIE)
    if session_id:
        delete_session(session_id)
    response = redirect_with_cookie("/?notice=Signed out. You are back in guest mode.")
    response.delete_cookie(SESSION_COOKIE, secure=config.SESSION_COOKIE_SECURE, samesite="lax")
    return response


@app.post("/samples")
async def upload_samples(request: Request, files: list[UploadFile] = File(...)) -> RedirectResponse:
    owner_key, _, _ = ensure_session(request)
    if len(files) > config.MAX_UPLOAD_FILES:
        return redirect_with_cookie(f"/?error=Please upload at most {config.MAX_UPLOAD_FILES} files at a time.")
    existing_samples = sample_count(owner_key)
    remaining_slots = config.MAX_SAMPLES_PER_OWNER - existing_samples
    if remaining_slots <= 0:
        return redirect_with_cookie(f"/?error=You already reached the {config.MAX_SAMPLES_PER_OWNER} sample limit.")
    saved = 0
    for file in files[:remaining_slots]:
        content = await file.read()
        if content:
            try:
                filename, clean_content = prepare_uploaded_image(file.filename, content)
            except ValueError as exc:
                return redirect_with_cookie(f"/?error={exc}")
            add_sample(owner_key, filename, clean_content)
            saved += 1
    if saved == 0:
        return redirect_with_cookie("/?error=Please choose at least one handwriting image.")
    return redirect_with_cookie(f"/?notice=Uploaded {saved} handwriting sample(s).")


@app.post("/samples/labelled")
async def upload_labelled_sample(
    request: Request,
    file: UploadFile = File(...),
    transcription: str = Form(...),
) -> RedirectResponse:
    owner_key, _, _ = ensure_session(request)
    if sample_count(owner_key) >= config.MAX_SAMPLES_PER_OWNER:
        return redirect_with_cookie(f"/?error=You already reached the {config.MAX_SAMPLES_PER_OWNER} sample limit.")
    try:
        clean_transcription = validate_text_length(
            transcription,
            config.MAX_TRANSCRIPTION_CHARS,
            "the exact text written in the sample",
        )
    except ValueError as exc:
        return redirect_with_cookie(f"/?error={exc}")
    content = await file.read()
    if not content:
        return redirect_with_cookie("/?error=Please choose a handwriting image to upload.")
    try:
        filename, clean_content = prepare_uploaded_image(file.filename, content)
    except ValueError as exc:
        return redirect_with_cookie(f"/?error={exc}")
    add_sample(owner_key, filename, clean_content, clean_transcription)
    return redirect_with_cookie("/?notice=Uploaded 1 labelled handwriting sample.")


@app.post("/samples/{sample_id}/delete")
async def remove_sample(request: Request, sample_id: int) -> RedirectResponse:
    owner_key, _, _ = ensure_session(request)
    delete_sample(sample_id, owner_key)
    return redirect_with_cookie("/?notice=Sample removed.")


@app.get("/media/sample/{sample_id}")
def sample_media(request: Request, sample_id: int) -> FileResponse:
    owner_key, _, _ = ensure_session(request)
    sample = get_sample(sample_id, owner_key)
    if sample is None:
        raise HTTPException(status_code=404)
    return FileResponse(sample["path"])


@app.get("/media/generation/{generation_id}")
def generation_media(request: Request, generation_id: int) -> FileResponse:
    owner_key, _, _ = ensure_session(request)
    generation = get_generation(generation_id, owner_key)
    if generation is None:
        raise HTTPException(status_code=404)
    return FileResponse(generation["page_path"], filename="generated_page.png")


@app.post("/generate")
async def generate(
    request: Request,
    text: str = Form(...),
    seed: int = Form(config.DEFAULT_SEED),
    steps: int = Form(config.DDIM_STEPS),
) -> RedirectResponse:
    owner_key, _, _ = ensure_session(request)
    samples = list_samples(owner_key)
    if not samples:
        return redirect_with_cookie("/?error=Upload at least one handwriting sample before generating.")
    if steps not in {config.FAST_DDIM_STEPS, config.DDIM_STEPS, config.QUALITY_DDIM_STEPS}:
        return redirect_with_cookie("/?error=Please choose a supported generation speed.")
    if seed < 0 or seed > 999999:
        return redirect_with_cookie("/?error=Please choose a seed between 0 and 999999.")
    reference_paths = [Path(sample["path"]) for sample in samples[:5]]
    try:
        page_image, word_images, tokens = generate_page(
            get_engine(),
            text,
            reference_paths,
            seed=seed,
            steps=steps,
        )
        output_dir = generation_output_dir(owner_key)
        paths = save_generation_outputs(page_image, word_images, tokens, output_dir=output_dir)
        generation = add_generation(owner_key, text, paths["page"])
    except Exception as exc:
        logger.exception("Generation failed.")
        set_engine_error(exc) if engine is None else None
        return redirect_with_cookie(f"/?error=Generation failed: {exc}")
    return redirect_with_cookie(f"/?notice=Generation complete.&latest={generation['id']}")

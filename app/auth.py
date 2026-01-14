import os

import requests
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse

router = APIRouter()

SPOTIFY_CLIENT_ID = "SPOTFIY CLIENT TOKEN"
SPOTIFY_CLIENT_SECRET = "SPOTIFY CLIENT SCRET"
REDIRECT_URI = "http://localhost:8000/callback"

SCOPES = "user-top-read user-read-email user-read-private user-library-read"

@router.get("/login")
def login():
    url = (
        "https://accounts.spotify.com/authorize"
        f"?client_id={SPOTIFY_CLIENT_ID}"
        f"&response_type=token"
        f"&redirect_uri={REDIRECT_URI}"
        f"&scope={SCOPES.replace(' ', '%20')}"
    )
    return RedirectResponse(url)

@router.get("/callback")
def callback(request: Request):
    code = request.query_params.get("code")

    res = requests.post(
        "https://accounts.spotify.com/api/token",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "client_id": SPOTIFY_CLIENT_ID,
            "client_secret": SPOTIFY_CLIENT_SECRET,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    if res.status_code != 200:
        return JSONResponse(status_code=res.status_code, content=res.json())

    return res.json()  # includes access_token, refresh_token, etc.

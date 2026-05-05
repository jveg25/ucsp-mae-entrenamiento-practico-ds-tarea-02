"""Descarga archivos CSV desde Google Drive usando la API oficial."""

from __future__ import annotations

import io
import os
from pathlib import Path

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from loguru import logger


_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


def _get_service(credentials_path: str):
    creds = service_account.Credentials.from_service_account_file(
        credentials_path, scopes=_SCOPES
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def list_csv_files(folder_id: str, credentials_path: str) -> list[dict]:
    """Retorna lista de archivos CSV en la carpeta de Drive."""
    service = _get_service(credentials_path)
    query = f"'{folder_id}' in parents and mimeType='text/csv' and trashed=false"
    response = (
        service.files()
        .list(q=query, fields="files(id, name, size)", pageSize=100)
        .execute()
    )
    files = response.get("files", [])
    logger.info(f"Encontrados {len(files)} archivos CSV en Drive folder {folder_id}")
    return files


def download_file(file_id: str, file_name: str, dest_dir: Path, service) -> Path:
    """Descarga un archivo de Drive a disco."""
    dest_path = dest_dir / file_name
    if dest_path.exists():
        logger.info(f"  {file_name} ya existe, omitiendo descarga.")
        return dest_path

    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        status, done = downloader.next_chunk()
        if status:
            logger.debug(f"  {file_name}: {int(status.progress() * 100)}%")

    dest_path.write_bytes(buffer.getvalue())
    logger.info(f"  Descargado: {file_name} ({dest_path.stat().st_size / 1e6:.1f} MB)")
    return dest_path


def download_all(
    folder_id: str,
    credentials_path: str,
    dest_dir: Path,
) -> list[Path]:
    """Descarga todos los CSVs del folder de Drive. Idempotente."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    service = _get_service(credentials_path)
    files = list_csv_files(folder_id, credentials_path)

    if not files:
        raise RuntimeError(
            f"No se encontraron CSVs en Drive folder {folder_id}. "
            "Verificar que la carpeta fue compartida con la Service Account."
        )

    downloaded: list[Path] = []
    for f in files:
        path = download_file(f["id"], f["name"], dest_dir, service)
        downloaded.append(path)

    logger.success(f"Descarga completa: {len(downloaded)} archivos en {dest_dir}")
    return downloaded

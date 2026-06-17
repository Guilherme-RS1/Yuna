# YUNA

Projeto Python da assistente Yuna.

## Requisitos

- Python 3.11 ou superior
- Git
- Chaves de API configuradas em um arquivo `.env`

## Instalacao

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## Configuracao

Crie um arquivo `.env` a partir do modelo:

```powershell
Copy-Item .env.example .env
```

Depois preencha as chaves necessarias no `.env`.

## Execucao

```powershell
python -m yuna.main
```

## Testes

```powershell
pytest
```

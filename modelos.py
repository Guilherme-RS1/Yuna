import requests

try:
    print("🔍 Consultando o catálogo em tempo real do OpenRouter...")
    resposta = requests.get("https://openrouter.ai/api/v1/models").json()
    
    # Filtra apenas modelos que possuem 'vision' ou 'vl' no nome
    modelos_visao = [
        m['id'] for m in resposta.get('data', []) 
        if 'vision' in m['id'].lower() or '-vl' in m['id'].lower()
    ]
    
    print("\n🤖 MODELOS DE VISÃO DISPONÍVEIS AGORA NO OPENROUTER:\n")
    for modelo in sorted(modelos_visao):
        print(f" 👉 {modelo}")
        
except Exception as e:
    print(f"❌ Erro ao conectar na API: {e}")
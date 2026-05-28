import os
from collections import defaultdict

def mapear_estrutura_tcc(diretorio_raiz, arquivo_saida):
    # Extensões que queremos apenas contar (para economizar tokens)
    extensoes_agrupar = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.dcm'}
    # Pastas para ignorar
    pastas_ignoradas = {'.git', '__pycache__', '.venv', 'venv', '.n8n'}

    with open(arquivo_saida, 'w', encoding='utf-8') as f:
        f.write(f"Estrutura do Diretório: {os.path.basename(diretorio_raiz)}\n")
        f.write("="*50 + "\n\n")

        for root, dirs, files in os.walk(diretorio_raiz):
            # Remover pastas ignoradas da navegação
            dirs[:] = [d for d in dirs if d not in pastas_ignoradas]
            
            nivel = root.replace(diretorio_raiz, '').count(os.sep)
            indent = ' ' * 4 * nivel
            nome_pasta = os.path.basename(root)
            if not nome_pasta:
                nome_pasta = os.path.basename(diretorio_raiz)
            
            f.write(f"{indent}📁 {nome_pasta}/\n")
            
            contagem_imagens = defaultdict(int)
            arquivos_texto = []

            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in extensoes_agrupar:
                    contagem_imagens[ext] += 1
                else:
                    arquivos_texto.append(file)

            # Printar arquivos de código/texto individualmente
            sub_indent = ' ' * 4 * (nivel + 1)
            for txt_file in sorted(arquivos_texto):
                f.write(f"{sub_indent}📄 {txt_file}\n")
            
            # Printar o resumo das imagens
            for ext, count in contagem_imagens.items():
                f.write(f"{sub_indent}🖼️  [RESUMO] {count} arquivos {ext}\n")

if __name__ == "__main__":
    # Substitua pelo caminho da sua pasta do TCC
    caminho_tcc = "." 
    mapear_estrutura_tcc(caminho_tcc, "mapa_estrutural_tcc.txt")
    print("Mapa gerado com sucesso em 'mapa_estrutural_tcc.txt'.")
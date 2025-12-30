import os
import json
import shutil
import logging
from typing import Optional

from src.config.config import Config
from src.models.gemini_model import GeminiModel
from src.models.openai_model import OpenAIModel
from src.knowledge_base.knowledge_base import KnowledgeBase
from src.generators.outline.outline_generator import OutlineGenerator
from src.generators.content.content_generator import ContentGenerator
from src.generators.finalizer.finalizer import NovelFinalizer
from src.generators.common.utils import setup_logging


def create_model(model_config: dict):
    """创建AI模型实例"""
    logging.info(f"正在创建模型: {model_config['type']} - {model_config['model_name']}")
    if model_config["type"] == "gemini":
        return GeminiModel(model_config)
    elif model_config["type"] == "openai":
        return OpenAIModel(model_config)
    else:
        raise ValueError(f"不支持的模型类型: {model_config['type']}")


def auto_ocnovel(config_path: str, extra_prompt: Optional[str] = None) -> bool:
    """
    自动执行完整的小说生成流程
    
    Args:
        config_path: 配置文件路径
        extra_prompt: 额外提示词（可选）
    
    Returns:
        bool: 是否成功完成自动生成流程
    """
    # 检查配置文件是否存在
    if not os.path.exists(config_path):
        logging.error(f"错误: 指定的配置文件 '{config_path}' 未找到。")
        return False
    
    try:
        # 加载配置
        config = Config(config_path)
        
        # 设置日志并清理旧日志
        setup_logging(config.log_config["log_dir"], clear_logs=True)
        logging.info(f"配置 {config_path} 加载完成")
        
        # 获取小说标题并创建专属备份目录
        novel_title = config.novel_config.get("title")
        if not novel_title:
            logging.error("配置文件 'novel_config' 中缺少 'title' 键，无法创建专属输出目录。")
            novel_title = "default_novel"
            logging.warning(f"将使用默认小说标题: {novel_title}")
        
        safe_novel_title = novel_title
        base_output_dir = config.output_config.get("output_dir", "data/output")
        novel_output_dir = os.path.join(base_output_dir, safe_novel_title)
        os.makedirs(novel_output_dir, exist_ok=True)
        logging.info(f"小说专属输出目录已创建/确认存在: {novel_output_dir}")
        
        # 复制配置文件快照
        config_snapshot_path = os.path.join(novel_output_dir, "config_snapshot.json")
        try:
            shutil.copy2(config_path, config_snapshot_path)
            logging.info(f"配置文件快照已保存至: {config_snapshot_path}")
        except Exception as e:
            logging.error(f"复制配置文件快照失败: {e}", exc_info=True)
        
        # 创建模型实例
        logging.info("正在初始化AI模型...")
        content_model = create_model(config.model_config["content_model"])
        outline_model = create_model(config.model_config["outline_model"])
        embedding_model = create_model(config.model_config["embedding_model"])
        logging.info("AI模型初始化完成")
        
        # 创建知识库
        logging.info("正在初始化知识库...")
        knowledge_base = KnowledgeBase(
            config.knowledge_base_config,
            embedding_model
        )
        logging.info("知识库初始化完成")
        
        # 实例化 Finalizer
        finalizer = NovelFinalizer(config, content_model, knowledge_base)
        logging.info("NovelFinalizer 初始化完成")
        
        # 重新初始化日志系统，并清理旧日志
        setup_logging(config.log_config["log_dir"], clear_logs=True)
        logging.info("--- 执行自动生成流程 ---")
        
        # 自动流程需要实例化所有生成器
        outline_generator = OutlineGenerator(config, outline_model, knowledge_base, content_model)
        content_generator = ContentGenerator(config, content_model, knowledge_base, finalizer=finalizer)
        
        # 从 summary.json 获取当前章节进度
        summary_file = os.path.join(base_output_dir, "summary.json")
        start_chapter_index = 0  # Default to 0 (start from chapter 1)
        if os.path.exists(summary_file):
            try:
                with open(summary_file, 'r', encoding='utf-8') as f:
                    summary_data = json.load(f)
                    # 获取最大的章节号作为当前进度
                    chapter_numbers = [int(k) for k in summary_data.keys() if k.isdigit()]
                    start_chapter_index = max(chapter_numbers) if chapter_numbers else 0
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logging.warning(f"读取或解析摘要文件 {summary_file} 失败: {e}. 将从头开始。")
                start_chapter_index = 0  # Reset on error
        
        content_generator.current_chapter = start_chapter_index  # Set generator's start point
        actual_start_chapter_num = start_chapter_index + 1
        
        # 从config.json获取目标章节数
        end_chapter = config.novel_config.get("target_chapters")
        if not end_chapter or not isinstance(end_chapter, int) or end_chapter <= 0:
            logging.error("配置文件中未找到有效的目标章节数设置 (target_chapters)")
            return False
        
        logging.info(f"自动生成范围：从第 {actual_start_chapter_num} 章开始，目标共 {end_chapter} 章")
        
        # 1. 检查并生成大纲
        logging.info("步骤 1: 检查并生成大纲...")
        outline_generator._load_outline()  # Ensure outline is loaded
        current_outline_count = len(outline_generator.chapter_outlines)
        
        if current_outline_count < end_chapter:
            logging.info(f"当前大纲章节数 ({current_outline_count}) 小于目标章节数 ({end_chapter})，将生成缺失的大纲...")
            outline_success = outline_generator.generate_outline(
                novel_type=config.novel_config.get("type"),
                theme=config.novel_config.get("theme"),
                style=config.novel_config.get("style"),
                mode='replace',
                replace_range=(current_outline_count + 1, end_chapter),
                extra_prompt=extra_prompt
            )
            if not outline_success:
                logging.error("大纲生成失败，停止流程。")
                return False
            logging.info("缺失章节大纲生成成功！")
        else:
            logging.info(f"大纲章节数充足（当前：{current_outline_count}，目标：{end_chapter}），无需生成新大纲。")
        
        # Ensure content_generator always loads the outline before proceeding
        content_generator._load_outline()
        
        # Check if start chapter is already beyond target
        if actual_start_chapter_num > end_chapter:
            logging.info(f"起始章节 ({actual_start_chapter_num}) 已超过目标章节 ({end_chapter})，无需生成内容。")
            return True  # Nothing to do, considered success
        else:
            # 2. 生成内容 (ContentGenerator now handles finalization internally)
            logging.info(f"步骤 2: 生成内容 (包含定稿)，从第 {actual_start_chapter_num} 章开始...")
            # The generate_content call will handle chapters from generator.current_chapter up to the end of the outline
            # We rely on the loaded outline length to determine the end point.
            # We need to ensure the outline actually covers up to end_chapter
            # Now that content_generator._load_outline() is guaranteed to run, this check should be correct
            if len(content_generator.chapter_outlines) < end_chapter:
                logging.error(f"错误：大纲加载后章节数 ({len(content_generator.chapter_outlines)}) 仍小于目标章节数 ({end_chapter})。")
                return False
            
            # Call generate_content without target_chapter to process remaining chapters from current_chapter
            content_success = content_generator.generate_content(
                external_prompt=extra_prompt
            )
            
            if not content_success:
                logging.error("内容生成或定稿过程中失败，停止流程。")
                return False
            logging.info("内容生成及定稿成功！")
        
        logging.info("自动生成流程全部完成！")
        return True
        
    except FileNotFoundError as e:
        logging.error(f"文件未找到错误: {str(e)}。请检查配置文件路径和配置文件中引用的路径是否正确。", exc_info=True)
        return False
    except KeyError as e:
        logging.error(f"配置项缺失错误: 键 '{str(e)}' 在配置文件中未找到。请检查 config.json 文件。", exc_info=True)
        return False
    except Exception as e:
        logging.error(f"程序执行出错: {str(e)}", exc_info=True)
        return False


if __name__ == "__main__":
    # 示例用法
    import argparse
    
    parser = argparse.ArgumentParser(description='自动小说生成函数')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--extra-prompt', type=str, help='额外提示词')
    
    args = parser.parse_args()
    
    success = auto_ocnovel(args.config, args.extra_prompt)
    print("自动生成成功！" if success else "自动生成失败！")

"""
北疆非遗多模态检索平台 - 应用工厂
"""
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from config import Config

db = SQLAlchemy()


def create_app(config_class=Config):
    """创建 Flask 应用实例"""
    app = Flask(__name__)
    app.config.from_object(config_class)

    # 初始化扩展
    db.init_app(app)

    # 确保上传目录存在
    import os
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    # 注册蓝图（路由）
    from app.routes import main_bp
    app.register_blueprint(main_bp)

    # 注册 API 蓝图
    from app.api import api_bp
    app.register_blueprint(api_bp, url_prefix='/api')

    # 数据库初始化
    with app.app_context():
        from app.database import init_sample_data
        db.create_all()
        init_sample_data()

    return app

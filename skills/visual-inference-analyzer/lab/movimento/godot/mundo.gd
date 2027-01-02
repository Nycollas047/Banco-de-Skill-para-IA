extends Node3D
## Chão quadriculado de 1 m, luz, câmera que segue e o texto das teclas.

var camera := Camera3D.new()
var giro := 0.6
var alto := 0.16
var longe := 3.1
var texto := Label.new()

func _ready() -> void:
	var chao := StaticBody3D.new()
	var forma := CollisionShape3D.new()
	forma.shape = WorldBoundaryShape3D.new()
	chao.add_child(forma)
	var piso := MeshInstance3D.new()
	var plano := PlaneMesh.new()
	plano.size = Vector2(80, 80)
	piso.mesh = plano
	var tinta := ShaderMaterial.new()
	tinta.shader = Shader.new()
	tinta.shader.code = "shader_type spatial; varying vec3 p; void vertex(){p=VERTEX;} void fragment(){vec2 q=floor(p.xz); float c=mod(q.x+q.y,2.0); ALBEDO=mix(vec3(0.30,0.33,0.38),vec3(0.38,0.41,0.46),c); ROUGHNESS=0.9;}"
	piso.material_override = tinta
	chao.add_child(piso)
	add_child(chao)
	var sol := DirectionalLight3D.new()
	sol.rotation_degrees = Vector3(-50, 35, 0)
	sol.shadow_enabled = true
	sol.light_energy = 0.75
	add_child(sol)
	var ceu := WorldEnvironment.new()
	ceu.environment = Environment.new()
	ceu.environment.background_mode = Environment.BG_COLOR
	ceu.environment.background_color = Color(0.16, 0.18, 0.23)
	ceu.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	ceu.environment.ambient_light_color = Color(0.7, 0.75, 0.85)
	ceu.environment.ambient_light_energy = 0.35
	add_child(ceu)
	camera.fov = 50
	add_child(camera)
	texto.position = Vector2(16, 12)
	texto.add_theme_font_size_override("font_size", 18)
	var tela := CanvasLayer.new()
	tela.add_child(texto)
	add_child(tela)

func _unhandled_input(e: InputEvent) -> void:
	if e is InputEventMouseMotion and e.button_mask != 0:
		giro -= e.relative.x * 0.006
		alto = clampf(alto + e.relative.y * 0.004, 0.02, 1.3)
	if e is InputEventMouseButton and e.pressed:
		if e.button_index == MOUSE_BUTTON_WHEEL_UP: longe = maxf(1.2, longe * 0.9)
		if e.button_index == MOUSE_BUTTON_WHEEL_DOWN: longe = minf(12.0, longe * 1.1)

func _process(_d: float) -> void:
	var alvo: Vector3 = $Personagem.meio()
	camera.position = alvo + Vector3(sin(giro) * cos(alto), sin(alto), cos(giro) * cos(alto)) * longe
	camera.look_at(alvo)
	texto.text = "WASD andar   Shift correr   Espaço pular   1 a 9 gestos   R soltar o corpo (ragdoll)   arraste o mouse: câmera\n" + $Personagem.resumo()
